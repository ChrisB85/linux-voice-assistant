#!/usr/bin/env python3
import argparse
import asyncio
import errno
import functools
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, NoReturn, Optional, Tuple, TypeVar

import numpy as np
import soundcard as sc
from aioesphomeapi.api_pb2 import NumberStateResponse  # type: ignore  # pylint: disable=no-name-in-module
from pymicro_wakeword import MicroWakeWordFeatures
from pyopen_wakeword import OpenWakeWord, OpenWakeWordFeatures

from .encryption import encryption_key_path, read_or_create_encryption_key
from .microphone import (
    MicrophoneActivity,
    ReconnectingRecorder,
    find_input_device,
    input_device_lines,
    select_default_microphone,
    split_input_devices,
    wait_for_microphone,
    watch_microphone,
)
from .microphone_flat import FlatSignalWatch, flat_event, reset_and_reopen, reset_usb_device
from .migrations import migrate_preferences
from .models import DetectionResult, Preferences, ServerState, initial_stop_word_threshold
from .internet import InternetMonitor, parse_targets
from .mpv_player import MpvMediaPlayer
from .network import EsphomeEndpoint, follow_interface_address
from .peer_ducking import PEER_CONVERSATION_OWNER, PeerConversationDucking
from .peripheral_api import LVAEvent, PeripheralAPIServer
from .pipeline.choice import stored_pipeline_choice
from .player.output_devices import list_output_devices, output_device_exists
from .player.entity_sink_volume import create_entity_sink_volume, start_entity_sink_volume
from .player.system_volume import apply_startup_volume, create_system_volume, start_system_volume
from .satellite import VoiceSatelliteProtocol
from .sendspin.bridge import create_sendspin_player, create_server_stream_ducker, start_sendspin_bridge, start_server_stream_ducker
from .startup_paths import check_paths, log_path_errors, required_paths
from .stop_word import process_stop_word
from .timers import TimerList
from .util import (
    has_link,
    get_default_interface,
    get_default_ipv4,
    get_esphome_version,
    get_version,
    resolve_mac_address,
    warn_about_removed_options,
)
from .wake_word.detection import ActiveWakeWord, apply_sensitivities, gate_wake_words, process_wake_words, select_active_wake_words, stored_slot_sensitivities, wake_words_need_refresh
from .wake_word.names import replace_hidden_wake_words
from .wake_word.wake_word import load_available_wake_words, load_stop_model, load_wake_models, wake_word_ids_for_selections, wake_word_selections_for_ids
from .arbitration import Arbiter, parse_pair_offsets, parse_peers
from .wake_metrics import DEFAULT_NOISE_MS, DEFAULT_WORD_MS, NEAR_MISS_LOOKBACK_S, LevelHistory, SoloMisses, WakePeaks, WakeTrace, format_metrics, format_near_miss, SCORES
from .webrtc import WebRTCProcessor
from .zeroconf import start_discovery

_LOGGER = logging.getLogger(__name__)
_Cap = TypeVar("_Cap")

_LOG_FORMAT = "%(asctime)s.%(msecs)03d %(levelname)s:%(name)s:%(message)s"
_LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_MODULE_DIR = Path(__file__).parent
_REPO_DIR = _MODULE_DIR.parent
_WAKEWORDS_DIR = _REPO_DIR / "wakewords"
_SOUNDS_DIR = _REPO_DIR / "sounds"


# -----------------------------------------------------------------------------


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--name",
        help="Real name for the device",
    )
    parser.add_argument(
        "--audio-input-device",
        help="Name (or a part of it) of the audio input device, see --list-input-devices. Microphones are searched first, then monitor sources. "
        "Without it, the default input of the audio server is used, or the first microphone if the default input is a monitor source",
    )
    parser.add_argument(
        "--list-input-devices",
        action="store_true",
        help="List audio input devices (microphones and monitor sources separately) and exit",
    )
    parser.add_argument(
        "--audio-input-block-size",
        type=int,
        default=1024,
    )
    parser.add_argument(
        "--audio-output-device",
        default="pulse",
        help="Name for the audio output device, use a pulse/... name (see --list-output-devices)",
    )
    parser.add_argument(
        "--music-output-device",
        help="mpv name for the music/media output device (defaults to --audio-output-device)",
    )
    parser.add_argument(
        "--enable-volume-hardware-sync",
        type=int,
        default=0,
        choices=(0, 1),
        help="1 sets LVA's volume on the sink of --audio-output-device (and --music-output-device) in PulseAudio/PipeWire instead of in its own players, "
        "and takes over changes of that sink volume (for example from the volume buttons of a USB speaker); the players then stay at 100 %%. "
        "0 sets the volume in LVA's own players (default: %(default)s)",
    )
    parser.add_argument(
        "--sink-volume-entity",
        default=None,
        metavar="ENTITY_ID",
        help="On/off entity in Home Assistant, for example a night mode switch, that sets the volume of the sink of --audio-output-device "
        "(and --music-output-device) in PulseAudio/PipeWire: --sink-volume-on while it is on, --sink-volume-off while it is off. "
        "LVA's own volume stays as it is. Unset turns it off (default: %(default)s)",
    )
    parser.add_argument("--sink-volume-on", type=float, default=None, help="Sink volume in percent (0-100) while --sink-volume-entity is on")
    parser.add_argument("--sink-volume-off", type=float, default=None, help="Sink volume in percent (0-100) while --sink-volume-entity is off")
    parser.add_argument(
        "--mpv-player-duck-mode",
        default="duck",
        choices=("duck", "pause"),
        help="What the music player does while the assistant talks, an announcement plays or a timer rings: "
        "duck lowers the volume to 50 %%, pause pauses the music and resumes it afterwards (default: %(default)s)",
    )
    parser.add_argument(
        "--enable-sendspin-bridge",
        type=int,
        default=1,
        choices=(0, 1),
        help="1 controls a Sendspin player (sendspin-cli, e.g. the Music Assistant Local Audio add-on) through its control socket: "
        "ducking, media player state, play/pause/stop, volume and mute. 0 turns it off (default: %(default)s)",
    )
    parser.add_argument(
        "--sendspin-control-dir",
        default="/run/sendspin-cli/socket",
        help="Directory that holds control.sock, the control socket of the Sendspin player. Nothing is controlled through the socket while it does not exist " "(default: %(default)s)",
    )
    parser.add_argument(
        "--sendspin-volume-sync",
        type=int,
        default=1,
        choices=(0, 1),
        help="1 shares the volume and mute of LVA with the Sendspin player (its group volume). 0 keeps them apart, for a player on its own "
        "output: playback control and ducking still work (default: %(default)s)",
    )
    parser.add_argument(
        "--sendspin-duck-max-volume",
        type=int,
        default=None,
        help="The most the Sendspin player sounds like while ducked, 0-100 (pulse mode: its own volume, duck mode: the group volume). "
        "Louder music comes down to it, quieter is left alone. Unset ducks to half (default: %(default)s)",
    )
    parser.add_argument(
        "--sendspin-duck-peer-max-volume",
        type=int,
        default=None,
        help="Like --sendspin-duck-max-volume, while another satellite of --duck-for-satellite is in a conversation. Unset uses --sendspin-duck-max-volume (default: %(default)s)",
    )
    parser.add_argument(
        "--duck-for-satellite",
        action="append",
        default=[],
        metavar="ENTITY_ID",
        help="assist_satellite entity of another satellite in Home Assistant. While it listens, processes or responds, LVA ducks its "
        "music too, with the caps of --duck-stream-peer-max-level and --sendspin-duck-peer-max-volume. Repeat for more satellites. "
        "Home Assistant must allow the device to perform actions, so it sends their states",
    )
    parser.add_argument(
        "--duck-for-release-delay",
        type=float,
        default=2.0,
        help="Seconds the music stays ducked after the last satellite of --duck-for-satellite left its turn, so a follow-up question does not raise it in between (default: %(default)s)",
    )
    parser.add_argument(
        "--duck-stream-server",
        default=None,
        help="Sound server (in the form of PULSE_SERVER, e.g. unix:/run/lva/ha-pulse.sock) that plays the stream of a music player on another "
        "machine whose control socket LVA cannot reach, for example the Local Audio add-on on the Home Assistant host. LVA lowers that stream "
        "to 50 %% while the assistant talks, an announcement plays or a timer rings. Unset turns it off (default: %(default)s)",
    )
    parser.add_argument(
        "--duck-stream-level-entity",
        default=None,
        help="Home Assistant entity whose state is the volume level of the player in --duck-stream-server outside its stream, for example the "
        "volume steps of an amplifier. With --duck-stream-max-level and --duck-stream-db-per-level the stream comes down to that level instead of "
        "half (default: %(default)s)",
    )
    parser.add_argument(
        "--duck-stream-max-level",
        type=float,
        default=None,
        help="Level of --duck-stream-level-entity the music comes down to while ducked; music at or below it is left alone (default: %(default)s)",
    )
    parser.add_argument(
        "--duck-stream-db-per-level",
        type=float,
        default=None,
        help="Loudness of one step of --duck-stream-level-entity in dB, measured (default: %(default)s)",
    )
    parser.add_argument(
        "--duck-stream-peer-max-level",
        type=float,
        default=None,
        help="Like --duck-stream-max-level, while another satellite of --duck-for-satellite is in a conversation. Unset uses --duck-stream-max-level (default: %(default)s)",
    )
    parser.add_argument(
        "--duck-stream-application",
        default="sendspin-cli",
        help="Application name of the stream ducked in --duck-stream-server (default: %(default)s)",
    )
    parser.add_argument(
        "--sendspin-player-duck-mode",
        default="pulse",
        choices=("pulse", "stop", "duck"),
        help="What happens to the Sendspin player while the assistant talks, an announcement plays or a timer rings: pulse lowers its sound stream "
        "in PulseAudio/PipeWire to 50 %% (the Local Audio add-on passes this on to its Sendspin group), stop stops it and starts it again afterwards, duck lowers the volume of the whole "
        "Sendspin group to 50 %% (default: %(default)s)",
    )
    parser.add_argument(
        "--list-output-devices",
        action="store_true",
        help="List audio output devices and exit",
    )
    parser.add_argument(
        "--mic-volume",
        type=int,
        default=None,
        choices=list(range(101)),
        help="Microphone volume level (0 to 100), overrides the stored value on every start. If not given, the stored value is used, or 100 if none is stored",
    )
    parser.add_argument("--mic-auto-gain", type=int, default=0, choices=list(range(32)))
    parser.add_argument("--mic-noise-suppression", type=int, default=0, choices=(0, 1, 2, 3, 4))
    parser.add_argument(
        "--audio-input-channels",
        type=int,
        default=1,
        choices=(1, 2),
        help="Number of mic channels to capture (1=mono, 2=mic + AEC reference channel); what is streamed to Home Assistant does not depend on it",
    )
    parser.add_argument(
        "--wake-word-root-dir",
        default=_WAKEWORDS_DIR,
        help="Root directory of the wake word layout: <origin>/<engine> with origin internal, downloaded or custom and engine microwakeword or openwakeword",
    )
    parser.add_argument(
        "--wake-word-dir",
        default=None,
        help="Removed and ignored, use --wake-word-root-dir",
    )
    parser.add_argument(
        "--download-dir",
        default=None,
        help="Removed and ignored, downloaded wake words are stored in <--wake-word-root-dir>/downloaded",
    )
    parser.add_argument(
        "--wake-model",
        default="okay_nabu",
        help="File name of the first active wake model",
    )
    parser.add_argument(
        "--wake-model-2",
        default="",
        help="File name of the second active wake model, used only when no wake words are stored yet (empty = no second wake word)",
    )
    parser.add_argument(
        "--stop-model",
        default="stop",
        help="File name of the stop model",
    )
    parser.add_argument(
        "--refractory-seconds",
        default=0.0,
        type=float,
        help="Seconds after an accepted wake word during which further detections are blocked (0 = off)",
    )
    parser.add_argument(
        "--continue-conversation-delay",
        type=float,
        default=0.5,
        help="Seconds to wait after TTS finishes before opening the mic for continued conversation (default: 0.5)",
    )
    parser.add_argument(
        "--wakeup-sound",
        default=str(_SOUNDS_DIR / "wake_word_triggered.flac"),
        help="Directory and file name for wake sound (when you say the wake word)",
    )
    parser.add_argument(
        "--start-listening-sound",
        default=str(_SOUNDS_DIR / "start_listening_button.flac"),
        help="Directory and file name and sound for start listening button (when you press button to talk)",
    )
    parser.add_argument(
        "--timer-finished-sound",
        default=str(_SOUNDS_DIR / "timer_finished.flac"),
        help="Directory and file name for timer finished sound",
    )
    parser.add_argument(
        "--processing-sound",
        default=str(_SOUNDS_DIR / "processing.wav"),
        help="Short sound to play while assistant is processing (thinking)",
    )
    parser.add_argument(
        "--mute-sound",
        default=str(_SOUNDS_DIR / "mute_switch_on.flac"),
        help="Sound to play when muting the assistant",
    )
    parser.add_argument(
        "--unmute-sound",
        default=str(_SOUNDS_DIR / "mute_switch_off.flac"),
        help="Sound to play when unmuting the assistant",
    )
    parser.add_argument(
        "--pipeline-ended-sound",
        default=str(_SOUNDS_DIR / "pipeline_ended_low.flac"),
        help="Sound to play when the voice pipeline ends without a response (e.g. no speech detected)",
    )
    parser.add_argument(
        "--no-internet-sound",
        default=str(_SOUNDS_DIR / "no_internet.flac"),
        help="Sound to play instead of starting a conversation when a wake word is heard without a network link or internet; empty = silent",
    )
    parser.add_argument(
        "--internet-check-targets",
        default="1.1.1.1:443,8.8.8.8:53",
        help="host:port comma-separated, checked by TCP connect in the background: no target reachable = no internet; empty = off",
    )
    parser.add_argument("--internet-check-interval", type=float, default=15.0, help="Seconds between internet checks")
    parser.add_argument("--internet-check-timeout", type=float, default=2.0, help="Seconds one TCP connect of the internet check may take")
    parser.add_argument(
        "--internet-check-failures",
        type=int,
        default=2,
        help="Checks in a row that reach no target before the satellite counts the internet as down (one success = up)",
    )
    parser.add_argument(
        "--microphone-flat-window",
        type=float,
        default=600.0,
        help="Seconds of recorded audio per check for a stuck microphone, whose level stops moving; 0 = off",
    )
    parser.add_argument(
        "--microphone-flat-spread-db",
        type=float,
        default=6.0,
        help="A window whose loudest and quietest block differ by less than this many dB counts as a stuck microphone",
    )
    parser.add_argument(
        "--microphone-reset-usb-device",
        default="",
        help="sysfs name of the microphone's USB device (e.g. 1-1), reset when the microphone is stuck; needs sudo without password; empty = only report",
    )
    parser.add_argument(
        "--microphone-reset-wait",
        type=float,
        default=10.0,
        help="Seconds the microphone may take to come back to the audio server after a USB reset; later counts as a failed reset",
    )
    parser.add_argument(
        "--microphone-flat-report-after",
        type=int,
        default=3,
        help="Reset of a stuck microphone reported as a lasting failure; resets go on every window until the level moves again",
    )
    parser.add_argument(
        "--continue-conversation-sound",
        default=str(_SOUNDS_DIR / "wake_word_triggered.flac"),
        help="Sound to play when the microphone re-opens for a follow-up question, if enabled with --enable-continue-conversation-sound 1",
    )
    parser.add_argument(
        "--button-double-press-sound",
        default=str(_SOUNDS_DIR / "button_double_press.flac"),
        help="Sound to play for button double press",
    )
    parser.add_argument(
        "--button-triple-press-sound",
        default=str(_SOUNDS_DIR / "button_triple_press.flac"),
        help="Sound to play for button triple press",
    )
    parser.add_argument(
        "--button-long-press-sound",
        default=str(_SOUNDS_DIR / "button_long_press.flac"),
        help="Sound to play for button long press",
    )
    parser.add_argument(
        "--preferences-file",
        default=_REPO_DIR / "preferences.json",
        help="Directory and file name for the preferences JSON file",
    )
    parser.add_argument(
        "--host",
        help="Optional host IP address to bind to (default: auto-detected by network interface)",
    )
    parser.add_argument(
        "--network-interface",
        help="Network interface the application listens on (default: auto-detected by gateway)",
    )
    parser.add_argument(
        "--mac-address",
        help="MAC address the device is known by in Home Assistant, e.g. 02:00:00:00:00:01 "
        "(default: the network interface's). Set it to keep one identity across interfaces, "
        "or to run several instances on one machine",
    )
    # Note that default port is also set in docker-entrypoint.sh
    parser.add_argument(
        "--port",
        type=int,
        default=6053,
        help="Port the application is listening on (default: 6053)",
    )
    parser.add_argument(
        "--enable-encryption",
        action="store_true",
        help="Encrypt the ESPHome API with the key from --encryption-key-file; Home Assistant then needs the same key, clients without it are refused",
    )
    parser.add_argument(
        "--encryption-key-file",
        help="File holding the encryption key (32 bytes, base64; for example from: openssl rand -base64 32). Default: encryption.key next to the preferences file. Created with a new random key if it does not exist",
    )
    parser.add_argument(
        "--enable-thinking-sound",
        action="store_true",
        help="Enable thinking sound on startup",
    )
    parser.add_argument(
        "--enable-continue-conversation-sound",
        type=int,
        default=0,
        choices=(0, 1),
        help="1 plays --continue-conversation-sound when the microphone re-opens for a follow-up question, 0 does not (default: %(default)s)",
    )
    parser.add_argument(
        "--voice-pipeline",
        default=None,
        choices=("standard", "second_verification", "incubator"),
        help=(
            "Sets the select 'Voice pipeline' at startup and stores it. second_verification only runs while Home Assistant asks "
            "for wake word audio, incubator is a placeholder; otherwise the standard pipeline runs. "
            "Not set: the stored value is kept (standard until changed)"
        ),
    )
    # ------------------------------------------------------------------
    # Peripheral API (LEDs, buttons, HAT boards)
    # ------------------------------------------------------------------
    parser.add_argument(
        "--peripheral-host",
        default="127.0.0.1",
        help="Bind address for the peripheral WebSocket API. The default accepts connections from this machine only, 0.0.0.0 accepts them from every device on the network (the API has no authentication) (default: %(default)s)",
    )
    parser.add_argument(
        "--peripheral-port",
        type=int,
        default=6055,
        help="Port for the peripheral WebSocket API (default: 6055)",
    )
    parser.add_argument(
        "--peripheral-volume-step",
        type=float,
        default=PeripheralAPIServer.DEFAULT_VOLUME_STEP,
        metavar="STEP",
        help="Volume change per button press, 0.0–1.0 (default: %(default)s)",
    )
    parser.add_argument(
        "--enable-remote-unmute",
        type=int,
        choices=(0, 1),
        default=1,
        help="1: Home Assistant can mute and unmute, like a peripheral (default: %(default)s). 0: only a peripheral can unmute; Home Assistant only shows the mute state.",
    )
    parser.add_argument(
        "--disable-peripheral-api",
        action="store_true",
        help="Disable the peripheral WebSocket API entirely",
    )
    parser.add_argument(
        "--enable-zeroconf",
        type=int,
        choices=(0, 1),
        default=1,
        help="Announce LVA via mDNS (default: %(default)s). Set 0 to not announce it: Home Assistant then no longer discovers it automatically, add it manually with the host IP address and --port.",
    )
    parser.add_argument(
        "--peripheral-startup-wait",
        default=None,
        metavar="SECONDS",
        help="Removed and ignored, LVA no longer waits for peripherals at startup",
    )
    # ------------------------------------------------------------------
    parser.add_argument(
        "--timed-announcement-expiry",
        type=float,
        default=5.0,
        help="Seconds after the start time Home Assistant wrote that it still applies to the next announcement (default: %(default)s)",
    )
    parser.add_argument(
        "--timed-announcement-max-lead",
        type=float,
        default=60.0,
        help="Seconds a start time from Home Assistant may be ahead; a later one is ignored and the announcement plays at once (default: %(default)s)",
    )
    parser.add_argument(
        "--timed-announcement-fetch-timeout",
        type=float,
        default=10.0,
        help="Network timeout in seconds of each download of a timed announcement; a failed download plays it at once (default: %(default)s)",
    )
    parser.add_argument(
        "--timed-announcement-samplerate",
        type=int,
        default=48000,
        help="Output sample rate of the voice player (replies, announcements): a timed announcement plays chime and speech "
        "as one stream, which keeps the audio output open between them only in a fixed format (default: %(default)s)",
    )
    parser.add_argument(
        "--timed-announcement-channels",
        default="stereo",
        help="Output channel layout (mpv --audio-channels) of the voice player, see --timed-announcement-samplerate (default: %(default)s)",
    )
    parser.add_argument(
        "--timer-max-ring-seconds",
        type=float,
        default=900.0,  # 15 minutes
        help="Seconds before a ringing timer auto-stops, 0 = ring until stopped (default: 900)",
    )
    parser.add_argument(
        "--timer-list-sync",
        type=int,
        default=1,
        choices=(0, 1),
        help="1 asks Home Assistant for its timer list (action timer_list.get_timers) after every connect. 0 keeps only the own list and the "
        "timer events, e.g. while Home Assistant has no timer_list or the device may not perform actions (default: %(default)s)",
    )
    parser.add_argument(
        "--wake-metrics-seconds",
        type=float,
        default=0.0,
        help="Log the raw microphone level of this many seconds before each wake word (to compare satellites in neighbouring rooms); 0 = off",
    )
    parser.add_argument(
        "--wake-near-miss-floor",
        type=float,
        default=0.0,
        help="With --wake-metrics-seconds: log a wake word probability peak over this value that no satellite turned into a detection "
        "(how close the model came to a word said but not heard); 0 = off",
    )
    parser.add_argument(
        "--wake-trace-seconds",
        type=float,
        default=0.0,
        help="Diagnostic: around each wake word event (own detection, a peer's claim, a near miss) log the model's probability of every "
        "chunk of this many seconds and record the model's input to --wake-trace-dir; 0 = off",
    )
    parser.add_argument("--wake-trace-dir", default="/dev/shm/lva-wake-trace", help="Directory of the --wake-trace-seconds recordings")
    parser.add_argument("--wake-trace-keep", type=int, default=40, help="How many --wake-trace-seconds recordings to keep (newest)")
    parser.add_argument(
        "--arbitration-peers",
        default="",
        help="Other satellites that hear the same wake words, host[:port] comma-separated: the one that heard the word best starts the conversation, not the first to report it; empty = off",
    )
    parser.add_argument("--arbitration-port", type=int, default=6056, help="UDP port the arbitration listens on (and the peers' default port)")
    parser.add_argument(
        "--arbitration-score",
        choices=["level", "snr"],
        default="level",
        help="What a satellite claims a wake word with: level = the word's loudest frame (needs each satellite's offset, not affected by a loud room), snr = the word over the room right before it",
    )
    parser.add_argument("--arbitration-window-ms", type=int, default=150, help="How long a satellite waits for the peers' claims of one wake word")
    parser.add_argument(
        "--arbitration-repeats",
        type=int,
        default=1,
        help="How many copies of a claim go to each peer (UDP over Wi-Fi loses some); they must fit in the window with --arbitration-repeat-ms",
    )
    parser.add_argument("--arbitration-repeat-ms", type=int, default=40, help="Time between the copies of one claim")
    parser.add_argument(
        "--arbitration-weak-floor",
        type=float,
        default=0.0,
        help="When a peer detects a wake word this satellite's model scored over this value but under its threshold, claim it weakly: "
        "the satellite that heard the word louder by --arbitration-weak-margin-db starts, though its model missed it; 0 = off",
    )
    parser.add_argument(
        "--arbitration-weak-margin-db",
        type=float,
        default=3.0,
        help="How much higher a weak claim's score must be than a detection's to take the word (the same on every satellite)",
    )
    parser.add_argument(
        "--arbitration-weak-latest-ms",
        type=int,
        default=150,
        help="How long after a peer's claim arrives this satellite may still claim the word weakly; later, the claim can reach the peer after its window",
    )
    parser.add_argument(
        "--arbitration-pair-offsets",
        default="",
        help="Offsets of satellite pairs, \"a/b=dB\" comma-separated: a's score gets dB more only against b, for a microphone that hears "
        "one neighbouring room too well; give every satellite the same list (empty = none)",
    )
    parser.add_argument(
        "--arbitration-offset-db",
        type=float,
        default=0.0,
        help="Added to this satellite's wake word score before the comparison: a negative value for a microphone that hears the next rooms too well",
    )
    parser.add_argument(
        "--wake-metrics-frame-ms",
        type=int,
        default=20,
        help="Length in milliseconds of one level frame of --wake-metrics-seconds",
    )
    parser.add_argument(
        "--listen-during-wake-sound",
        action="store_true",
        help="Start listening immediately after wake word detection, without waiting for the wake sound to finish",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Add this to enable debug logging",
    )
    parser.add_argument(
        "--colored-debug",
        action="store_true",
        help="Add this to enable colored debug logging",
    )
    parser.add_argument(
        "--output-only",
        action="store_true",
        help="Enable output only mode. The microphone is optional: without one, LVA runs without recording (no wake word, no stop word)",
    )
    args = parser.parse_args()

    try:
        entity_sink_volume = create_entity_sink_volume(
            args.sink_volume_entity,
            args.sink_volume_on,
            args.sink_volume_off,
            (args.audio_output_device, args.music_output_device),
            hardware_sync=args.enable_volume_hardware_sync == 1,
        )
    except ValueError as err:
        parser.error(str(err))

    if args.colored_debug:
        args.debug = True
        _setup_logging(args)
    elif args.debug:
        logging.basicConfig(level=logging.DEBUG, format=_LOG_FORMAT, datefmt=_LOG_DATE_FORMAT)
    else:
        logging.basicConfig(level=logging.INFO, format=_LOG_FORMAT, datefmt=_LOG_DATE_FORMAT)

    _LOGGER.debug(args)
    if args.list_input_devices:
        print("Audio Input devices:")
        print("=" * 13)
        for line in input_device_lines(split_input_devices(sc.all_microphones(include_loopback=True))):
            print(line)
        return

    if args.list_output_devices:
        from mpv import MPV

        output_devices = list_output_devices(MPV).devices
        if output_devices is None:
            sys.exit(1)
        print("Audio output devices:")
        print("=" * 14)

        for speaker in output_devices:
            print(speaker["name"] + ":", speaker["description"])
        return

    # Resolve network interface for mac-address detection
    if not args.network_interface:
        _LOGGER.info("No network interface specified, try to detect default interface")
        network_interface = get_default_interface()
        _LOGGER.info("Default interface detected: %s", network_interface)
    else:
        _LOGGER.info("Network interface specified")
        network_interface = args.network_interface
        _LOGGER.info("Using network interface: %s", network_interface)

    # Resolve ip_address where the application will be listening
    if not args.host:
        _LOGGER.info("No host (ip-address) specified, try to detect IP-Address")
        host_ip_address = get_default_ipv4(network_interface)
        _LOGGER.info("IP-Address detected: %s", host_ip_address)
    else:
        _LOGGER.info("Custom Host specified")
        _LOGGER.info("Using host: %s", args.host)
        host_ip_address = args.host

    # Resolve mac
    try:
        mac_address = resolve_mac_address(args.mac_address, network_interface)
    except ValueError as err:
        _LOGGER.error("%s, app stopped.", err)
        sys.exit(1)
    if args.mac_address:
        _LOGGER.info("Using custom MAC address: %s", mac_address)
    mac_address_clean = mac_address.replace(":", "").lower()

    # Resolve name
    if not args.name:
        _LOGGER.info("No friendly name specified, try to autogenerate name")
        friendly_name = f"LVA - {mac_address_clean}"
        _LOGGER.info("Friendly name autogenerated: %s", friendly_name)
    else:
        _LOGGER.info("Friendly name specified")
        _LOGGER.info("Using custom friendly name: %s", args.name)
        friendly_name = args.name

    device_name = f"lva-{mac_address_clean}"

    # Resolve and check the preferences and encryption key paths
    preferences_path = Path(args.preferences_file)
    key_path = encryption_key_path(args.encryption_key_file, preferences_path)

    path_errors = check_paths(
        required_paths(
            preferences_path=preferences_path,
            encryption_enabled=args.enable_encryption,
            encryption_key_path=key_path,
        )
    )
    if path_errors:
        log_path_errors(path_errors)
        _LOGGER.error("Cannot use the preferences or encryption key file, app stopped.")
        sys.exit(1)

    # Resolve encryption key
    noise_psk: Optional[bytes] = None
    if args.enable_encryption:
        noise_psk = read_or_create_encryption_key(key_path)
        if noise_psk is None:
            _LOGGER.error("Cannot use the encryption key file %s, app stopped.", key_path)
            sys.exit(1)
        _LOGGER.info("API encryption: enabled (key file %s)", key_path)
    else:
        _LOGGER.info("API encryption: disabled (plaintext)")

    _LOGGER.info("Device name: %s", device_name)

    # Resolve version
    version = get_version()
    _LOGGER.info("Version: %s", version)
    warn_about_removed_options(args.wake_word_dir, args.download_dir, peripheral_startup_wait=args.peripheral_startup_wait)

    # Resolve esphome version
    esphome_version = get_esphome_version()
    _LOGGER.info("ESPHome api version: %s", esphome_version)

    # Resolve microphone
    if args.audio_input_device is not None:
        try:
            args.audio_input_device = int(args.audio_input_device)
        except ValueError:
            pass

        mic = find_input_device(args.audio_input_device, sc.get_microphone, required=not args.output_only)
    else:
        mic = select_default_microphone(_default_input(), split_input_devices(sc.all_microphones(include_loopback=True)), required=not args.output_only)
    if mic is None and not args.output_only:
        _exit_with_input_devices()

    # Validate output devices, mpv silently accepts unknown names
    _check_output_devices([device for device in (args.audio_output_device, args.music_output_device) if device])

    # Load available wake words
    wake_word_root = Path(args.wake_word_root_dir)
    loaded_wake_words = load_available_wake_words(wake_word_root, args.stop_model)
    if loaded_wake_words is None:
        _LOGGER.error("Cannot use the wake word directories below %s, app stopped.", wake_word_root)
        sys.exit(1)

    available_wake_words = loaded_wake_words.available

    # Load preferences
    if preferences_path.exists():
        _LOGGER.debug("Loading preferences: %s", preferences_path)
        with open(preferences_path, "r", encoding="utf-8") as preferences_file:
            preferences_dict = json.load(preferences_file)
            preferences = Preferences.from_dict(preferences_dict)
    else:
        _LOGGER.info("No preferences file found, creating it with the defaults: %s", preferences_path)
        preferences = Preferences()
        preferences.save(preferences_path)

    migrated_preferences = migrate_preferences(preferences, available_wake_words)
    if migrated_preferences != preferences:
        preferences = migrated_preferences
        preferences.save(preferences_path)

    # Load volume from preferences on startup, and ensure it's between 0.0 and 1.0
    initial_volume = preferences.volume if preferences.volume is not None else 1.0
    initial_volume = max(0.0, min(1.0, float(initial_volume)))
    preferences.volume = initial_volume

    # Load button-lock state from preferences on startup. This must happen
    # before ServerState is constructed (and therefore before the peripheral
    # WebSocket server can accept any connection), because the very first
    # snapshot sent to a (re)connecting peripheral must already reflect the
    # persisted value — peripherals only learn the lock state from that
    # snapshot or a later button_lock_changed event, and nothing re-sends
    # a corrected snapshot after the fact.
    initial_button_controls_locked = bool(preferences.button_controls_locked)

    # The stored mute state must be in place before the first peripheral snapshot and the Mute switch are built, for the same reason.
    initial_muted = bool(preferences.muted)

    if args.enable_thinking_sound:
        preferences.thinking_sound = 1

    preferences.voice_pipeline = stored_pipeline_choice(preferences.voice_pipeline, args.voice_pipeline).value

    if args.mic_auto_gain or args.mic_noise_suppression:
        try:
            import webrtc_noise_gain  # type: ignore[import-untyped] # noqa: F401
        except ImportError:
            _LOGGER.exception("Extras for webrtc are not installed")
            sys.exit(1)

    if args.mic_volume is not None:
        preferences.mic_volume = args.mic_volume
    if args.mic_auto_gain > 0:
        preferences.mic_auto_gain = args.mic_auto_gain

    if args.mic_noise_suppression > 0:
        preferences.mic_noise_suppression = args.mic_noise_suppression

    stored_wake_word_ids = wake_word_ids_for_selections(preferences.active_wake_words, available_wake_words)
    active_wake_word_ids = replace_hidden_wake_words(stored_wake_word_ids, available_wake_words)
    if active_wake_word_ids != stored_wake_word_ids:
        preferences.active_wake_words = wake_word_selections_for_ids(active_wake_word_ids, available_wake_words)
        preferences.save(preferences_path)

    # Load wake/stop models
    wake_models, wake_word_slots, default_wake_words_loaded = load_wake_models(
        available_wake_words,
        [word for word in active_wake_word_ids if word is not None],
        first_default_wake_word_id=args.wake_model,
        second_default_wake_word_id=args.wake_model_2,
    )

    if default_wake_words_loaded:
        preferences.default_wake_words_pending = True

    # TODO: allow openWakeWord for "stop"
    stop_model = load_stop_model(list(reversed(loaded_wake_words.dirs)), args.stop_model)
    assert stop_model is not None

    # Sensitivities come from the preferences; missing ones are taken from the model files and stored
    initial_threshold = initial_stop_word_threshold(preferences.stop_word_sensitivity, stop_model.probability_cutoff)
    wake_word_layout: List[Optional[str]] = list(wake_word_slots) if default_wake_words_loaded else active_wake_word_ids
    first_sensitivity, second_sensitivity = stored_slot_sensitivities(
        active_wake_word_ids,
        wake_word_layout,
        available_wake_words,
        first_sensitivity=preferences.wake_word_1_sensitivity,
        second_sensitivity=preferences.wake_word_2_sensitivity,
    )
    sensitivities = (initial_threshold, first_sensitivity, second_sensitivity)
    if sensitivities != (preferences.stop_word_sensitivity, preferences.wake_word_1_sensitivity, preferences.wake_word_2_sensitivity):
        preferences.stop_word_sensitivity, preferences.wake_word_1_sensitivity, preferences.wake_word_2_sensitivity = sensitivities
        preferences.save(preferences_path)

    sendspin_player, sendspin_stream_ducker = create_sendspin_player(
        args.enable_sendspin_bridge == 1,
        args.sendspin_control_dir,
        args.sendspin_player_duck_mode,
        preferences,
        args.sendspin_duck_max_volume,
        owner_caps=_peer_caps(args.sendspin_duck_peer_max_volume),
    )

    internet = InternetMonitor(
        parse_targets(args.internet_check_targets),
        interval_s=args.internet_check_interval,
        failures_offline=args.internet_check_failures,
        timeout_s=args.internet_check_timeout,
    )

    state = ServerState(
        name=device_name,
        friendly_name=friendly_name,
        network_interface=network_interface,
        link_up=functools.partial(has_link, network_interface),
        internet_up=internet.is_up,
        mac_address=mac_address,
        ip_address=host_ip_address,
        version=version,
        esphome_version=esphome_version,
        entities=[],
        available_wake_words=available_wake_words,
        wake_words=wake_models,
        active_wake_words=set(wake_word_slots),
        stop_word=stop_model,
        music_player=MpvMediaPlayer(device=args.music_output_device or args.audio_output_device, name="music", duck_mode=args.mpv_player_duck_mode),
        tts_player=MpvMediaPlayer(
            device=args.audio_output_device,
            name="tts",
            output_format={"audio-samplerate": str(args.timed_announcement_samplerate), "audio-channels": args.timed_announcement_channels},
        ),
        alarm_player=MpvMediaPlayer(device=args.audio_output_device, name="alarm"),
        sendspin_player=sendspin_player,
        sendspin_volume_sync=args.sendspin_volume_sync == 1,
        music_stream_ducker=create_server_stream_ducker(
            args.duck_stream_server,
            args.duck_stream_application,
            preferences,
            args.duck_stream_max_level,
            args.duck_stream_db_per_level,
            owner_max_levels=_peer_caps(args.duck_stream_peer_max_level),
        ),
        duck_stream_level_entity=args.duck_stream_level_entity,
        system_volume=create_system_volume(args.enable_volume_hardware_sync == 1, (args.audio_output_device, args.music_output_device), sendspin_bridge=sendspin_player is not None),
        entity_sink_volume=entity_sink_volume,
        wakeup_sound=args.wakeup_sound,
        start_listening_sound=args.start_listening_sound,
        timer_finished_sound=args.timer_finished_sound,
        processing_sound=args.processing_sound,
        mute_sound=args.mute_sound,
        noise_psk=noise_psk,
        unmute_sound=args.unmute_sound,
        pipeline_ended_sound=args.pipeline_ended_sound,
        no_internet_sound=args.no_internet_sound,
        button_double_press_sound=args.button_double_press_sound,
        button_triple_press_sound=args.button_triple_press_sound,
        button_long_press_sound=args.button_long_press_sound,
        continue_conversation_sound=args.continue_conversation_sound,
        continue_conversation_sound_enabled=args.enable_continue_conversation_sound == 1,
        preferences=preferences,
        preferences_path=preferences_path,
        timers=TimerList.from_dicts(preferences.timers),
        refractory_seconds=args.refractory_seconds,
        continue_conversation_delay=args.continue_conversation_delay,
        output_only=args.output_only,
        wake_word_root=wake_word_root,
        volume=initial_volume,
        stop_word_threshold=initial_threshold,
        button_controls_locked=initial_button_controls_locked,
        muted=initial_muted,
        voice_pipeline=preferences.voice_pipeline,
        remote_unmute_enabled=args.enable_remote_unmute == 1,
        mic_volume=preferences.mic_volume,
        follow_up_timeout=preferences.follow_up_timeout,
        listen_timeout=preferences.listen_timeout,
        announcement_output_delay_ms=preferences.announcement_output_delay_ms,
        timed_announcement_expiry_s=args.timed_announcement_expiry,
        timed_announcement_fetch_timeout_s=args.timed_announcement_fetch_timeout,
        timed_announcement_max_lead_s=args.timed_announcement_max_lead,
        mic_auto_gain=preferences.mic_auto_gain,
        mic_noise_suppression=preferences.mic_noise_suppression,
        audio_input_channels=args.audio_input_channels,
        timer_max_ring_seconds=args.timer_max_ring_seconds,
        timer_list_sync=args.timer_list_sync == 1,
        listen_during_wake_sound=args.listen_during_wake_sound,
        wake_metrics_seconds=args.wake_metrics_seconds,
        wake_metrics_frame_ms=args.wake_metrics_frame_ms,
        wake_near_miss_floor=args.wake_near_miss_floor,
        wake_trace_seconds=args.wake_trace_seconds,
        wake_trace_dir=args.wake_trace_dir,
        wake_trace_keep=args.wake_trace_keep,
        arbitration_score=args.arbitration_score,
        arbitration_weak_floor=args.arbitration_weak_floor,
        arbiter=(Arbiter(friendly_name, parse_peers(args.arbitration_peers, args.arbitration_port), args.arbitration_window_ms / 1000, args.arbitration_offset_db,
                         repeats=args.arbitration_repeats, repeat_interval_s=args.arbitration_repeat_ms / 1000,
                         weak_margin_db=args.arbitration_weak_margin_db, weak_latest_s=args.arbitration_weak_latest_ms / 1000,
                         pair_offsets=parse_pair_offsets(args.arbitration_pair_offsets))
                 if args.arbitration_peers else None),
    )

    if args.duck_for_satellite:
        state.peer_ducking = PeerConversationDucking(args.duck_for_satellite, state.duck_music, state.unduck_music, args.duck_for_release_delay)

    if default_wake_words_loaded:
        # Fallback to the default model was used, save as active wake words
        _LOGGER.debug("Default wake words loaded, saving them in the preferences")
        state.preferences.active_wake_words = wake_word_selections_for_ids(list(wake_word_slots), available_wake_words)
        state.active_wake_words = set(wake_word_slots)
        state.wake_words = wake_models
        state.preferences.save(state.preferences_path)
        state.wake_words_changed = True

    if args.enable_thinking_sound or args.voice_pipeline is not None or args.mic_volume is not None or args.mic_auto_gain or args.mic_noise_suppression:
        state.preferences.save(state.preferences_path)

    apply_startup_volume(initial_volume, (state.music_player, state.tts_player, state.alarm_player), state.system_volume)

    # ------------------------------------------------------------------
    # Peripheral API (optional – LEDs, buttons, HAT boards)
    # ------------------------------------------------------------------
    peripheral_api: Optional[PeripheralAPIServer] = None
    if not args.disable_peripheral_api:
        peripheral_api = PeripheralAPIServer(
            host=args.peripheral_host,
            port=args.peripheral_port,
            volume_step=args.peripheral_volume_step,
        )
        peripheral_api.set_state(state)
        state.peripheral_api = peripheral_api

    # ------------------------------------------------------------------
    # ESPHome TCP server (with retry on EADDRINUSE)
    # ------------------------------------------------------------------
    loop = asyncio.get_running_loop()
    max_attempts = 15
    attempt = 1
    server = None

    # Validate VoiceSatelliteProtocol initialization BEFORE starting server
    # This catches errors like missing imports or broken initialization immediately
    # instead of failing silently only when first client connects
    _LOGGER.debug("Validating VoiceSatelliteProtocol initialization...")
    try:
        # Create test instance to run complete __init__ code path
        test_protocol = VoiceSatelliteProtocol(state)
        # Cleanup state reference
        test_protocol.state.satellite = None
        del test_protocol
        _LOGGER.debug("✅ VoiceSatelliteProtocol validation successful")
    except Exception:
        _LOGGER.critical("❌ FATAL ERROR in VoiceSatelliteProtocol initialization!", exc_info=True)
        _LOGGER.critical("Program will exit immediately - fix the error above first!")
        sys.exit(1)

    while attempt <= max_attempts:
        try:
            server = await loop.create_server(
                lambda: VoiceSatelliteProtocol(state),
                host=host_ip_address,
                port=args.port,
            )
            break  # connection successful, exit the loop
        except OSError as err:
            message = err.strerror or str(err)
            if err.errno == errno.EADDRINUSE:
                message = "address already in use"
            if attempt < max_attempts:
                _LOGGER.warning(
                    "Attempt %d/%d failed to bind on address (%s, %s): %s. Retrying in 1 second...",
                    attempt,
                    max_attempts,
                    host_ip_address,
                    args.port,
                    message,
                )
                await asyncio.sleep(1)
                attempt += 1
            else:
                _LOGGER.exception(
                    "All %d attempts failed to bind on address (%s, %s): %s",
                    max_attempts,
                    host_ip_address,
                    args.port,
                    message,
                )
                sys.exit(1)

    # ------------------------------------------------------------------
    # Audio processing thread
    # ------------------------------------------------------------------
    if state.arbiter is not None:
        state.arbiter.start(args.arbitration_port)
    internet.start()

    process_audio_thread: Optional[threading.Thread] = None
    microphone_watchdog: Optional[asyncio.Task] = None
    if mic is not None:
        microphone_activity = MicrophoneActivity()
        usb_device = args.microphone_reset_usb_device
        reopen_microphone = threading.Event()
        reset_microphone = (
            functools.partial(
                reset_and_reopen,
                functools.partial(reset_usb_device, usb_device),
                functools.partial(wait_for_microphone, mic.id, args.microphone_reset_wait),
                reopen_microphone.set,
            )
            if usb_device
            else None
        )
        flat_watch = FlatSignalWatch(
            rate=16000,
            window_s=args.microphone_flat_window,
            min_spread_db=args.microphone_flat_spread_db,
            report_after=args.microphone_flat_report_after,
            reset=reset_microphone,
            notify=lambda event, spread, attempt: state.broadcast([flat_event(event, spread, attempt)]),
        )
        process_audio_thread = threading.Thread(
            target=process_audio,
            args=(state, mic, args.audio_input_block_size, microphone_activity, flat_watch, reopen_microphone),
            daemon=True,
        )
        process_audio_thread.start()
        microphone_watchdog = loop.create_task(watch_microphone(microphone_activity, mic.name, _exit_without_microphone))

    # Auto discovery (zeroconf, mDNS)
    discovery = await start_discovery(
        enabled=args.enable_zeroconf == 1,
        port=args.port,
        name=state.name,
        mac_address=state.mac_address,
        host_ip_address=host_ip_address,
        encrypted=noise_psk is not None,
    )

    # ------------------------------------------------------------------
    # Start peripheral API and signal "getting started" to peripherals
    # ------------------------------------------------------------------
    if peripheral_api is not None:
        await peripheral_api.start()
        await peripheral_api.emit_event(LVAEvent.ZEROCONF, {"status": "getting_started"})
        if not state.connected:
            # The ESPHome server already serves, so Home Assistant may have connected before the peripheral API started
            await peripheral_api.emit_event(LVAEvent.LVA_STATUS, {"status": "starting"})

    countdown = loop.create_task(state.timer_alarm.run_countdown())
    sendspin_stream_ducking = start_sendspin_bridge(state, sendspin_stream_ducker)
    server_stream_ducking = start_server_stream_ducker(state)
    system_volume_following = start_system_volume(state)
    entity_sink_volume_setting = start_entity_sink_volume(state.entity_sink_volume)

    endpoint = EsphomeEndpoint(
        state=state,
        bound_ip=host_ip_address,
        server=server,  # type: ignore[arg-type]
        discovery=discovery,
        listen=lambda ip_address: loop.create_server(lambda: VoiceSatelliteProtocol(state), host=ip_address, port=args.port),
    )

    try:
        _LOGGER.info("Server started (host=%s, port=%s)", host_ip_address, args.port)
        if peripheral_api is not None and not state.connected:
            await peripheral_api.emit_event(LVAEvent.LVA_STATUS, {"status": "started"})
        if network_interface and not args.host:
            await follow_interface_address(
                interface=network_interface,
                bound_ip=host_ip_address,
                client_disconnected=state.client_disconnected,
                apply=endpoint.apply,
            )
        else:
            await server.serve_forever()  # type: ignore[union-attr]
    except KeyboardInterrupt:
        pass
    finally:
        if microphone_watchdog is not None:
            microphone_watchdog.cancel()
        countdown.cancel()
        if sendspin_stream_ducking is not None:
            sendspin_stream_ducking.cancel()
        if server_stream_ducking is not None:
            server_stream_ducking.cancel()
        if system_volume_following is not None:
            system_volume_following.cancel()
        if entity_sink_volume_setting is not None:
            entity_sink_volume_setting.cancel()
        await endpoint.close()
        if process_audio_thread is not None:
            process_audio_thread.join()
        if peripheral_api is not None:
            await peripheral_api.stop()

    _LOGGER.debug("Server stopped")


# -----------------------------------------------------------------------------
def _peer_caps(cap: Optional[_Cap]) -> Dict[str, _Cap]:
    """
    The ducking cap of the owner that ducks for another satellite's conversation (``--duck-for-satellite``).
    :param cap: The cap of its flag, None for the cap of the satellite's own conversation.
    """
    return {} if cap is None else {PEER_CONVERSATION_OWNER: cap}


def _check_output_devices(devices: List[str]) -> None:
    """
    Exit with status 1 if mpv does not know one of the output devices. Skips the check with a warning if mpv does not report its devices.
    :param devices: Device names of --audio-output-device and --music-output-device that are set.
    """
    if not devices:
        return
    from mpv import MPV

    output_devices = list_output_devices(MPV).devices
    if output_devices is None:
        _LOGGER.warning("Cannot check the audio output devices %s, starting without the check", devices)
        return
    for device in devices:
        if not output_device_exists(device, output_devices):
            _LOGGER.error("Audio output device %r not found.", device)
            _LOGGER.error("Available output devices:")
            for idx, speaker in enumerate(output_devices):
                _LOGGER.error("  [%d] %s: %s", idx, speaker["name"], speaker["description"])
            sys.exit(1)


def _setup_logging(args: argparse.Namespace) -> None:
    COLORS = {
        logging.DEBUG: "\033[36m",
        logging.INFO: "\033[32m",
        logging.WARNING: "\033[33m",
        logging.ERROR: "\033[31m",
        logging.CRITICAL: "\033[35m",
    }
    RESET = "\033[0m"

    original_format = logging.Formatter.format

    def colored_format(self, record: logging.LogRecord) -> str:
        color = COLORS.get(record.levelno, RESET)
        return f"{color}{original_format(self, record)}{RESET}"

    logging.Formatter.format = colored_format  # type: ignore

    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s.%(msecs)03d %(levelname)s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        handlers=[handler],
    )


# -----------------------------------------------------------------------------


def process_audio(
    state: ServerState,
    mic,
    block_size: int,
    microphone_activity: MicrophoneActivity,
    flat_watch: Optional[FlatSignalWatch] = None,
    reopen: Optional[threading.Event] = None,
):
    """
    Process audio chunks from the microphone.
    :param state: Shared server state.
    :param mic: soundcard microphone to record from.
    :param block_size: Frames per recorded block.
    :param microphone_activity: Receives every wait for the microphone, for the microphone watchdog.
    :param flat_watch: Receives every block of the primary channel, to find a microphone whose level stopped moving.
    :param reopen: Set after a reset of the microphone, to open the stream again on it.
    """
    n_channels = state.audio_input_channels

    wake_words: List[ActiveWakeWord] = []
    wake_words_refreshed = False
    micro_features: Optional[MicroWakeWordFeatures] = None
    micro_inputs: List[np.ndarray] = []

    oww_features: Optional[OpenWakeWordFeatures] = None
    oww_inputs: List[np.ndarray] = []
    has_oww = False

    last_active: Optional[float] = None
    webrtc: Optional[WebRTCProcessor] = None
    # the arbitration needs the word and the room before it (wake_snr); the log may ask for more
    history_s = max(state.wake_metrics_seconds, (DEFAULT_WORD_MS + DEFAULT_NOISE_MS) / 1000 if state.arbiter is not None else 0)
    levels = LevelHistory(state.wake_metrics_frame_ms, history_s) if history_s > 0 else None
    # a wake word this satellite did not detect, claimed by a peer or by nobody: log how close its own model came (only with the wake metrics log)
    peaks = None
    if levels is not None and state.wake_metrics_seconds > 0:
        solo = SoloMisses(state.wake_near_miss_floor, functools.partial(_log_solo_miss, state, levels)) if state.wake_near_miss_floor > 0 else None
        peaks = WakePeaks(max(history_s, state.wake_trace_seconds + 1), solo) if state.arbiter is not None or solo is not None or state.wake_trace_seconds > 0 else None
        if peaks is not None and state.arbiter is not None:
            state.arbiter.on_peer_only = functools.partial(_log_near_miss, state, levels, peaks)
    # a word a peer detected and this satellite's model scored just under its threshold: claim it weakly (arbitration.Arbiter)
    if levels is not None and state.arbiter is not None and state.arbitration_weak_floor > 0:
        peaks = peaks or WakePeaks(history_s)
        state.arbiter.weak_probe = functools.partial(_weak_probe, state, levels, peaks)
    # diagnostic trace of the model's probability and input around each wake word event (--wake-trace-seconds)
    if peaks is not None and state.wake_trace_seconds > 0:
        state.wake_trace = WakeTrace(state.wake_trace_seconds, state.wake_trace_dir, state.wake_trace_keep, peaks, _LOGGER.info)
    stop_word_running = False
    wake_word_running = False

    try:
        _LOGGER.debug("Opening audio input device: %s", mic.name)
        with ReconnectingRecorder(mic, n_channels, block_size, microphone_activity, reopen=reopen) as mic_in:
            while True:
                # Shape: (block_size, n_channels) for stereo, (block_size, 1) for mono.
                raw = mic_in.record(block_size)  # float32, range [-1, 1]
                mic_vol_scalar = max(0.1, min(1.0, state.mic_volume / 100.0))

                # Build per-channel byte arrays.  Channel 0 is the primary
                # microphone; channel 1 (when present) is the reference/speaker
                # feed used for server-side AEC.
                channel_chunks: list[bytes] = []
                for ch in range(n_channels):
                    col = raw[:, ch] if n_channels > 1 else raw.reshape(-1)
                    channel_chunks.append(_float_to_pcm16(col, mic_vol_scalar))

                primary = raw[:, 0] if n_channels > 1 else raw.reshape(-1)  # before mic volume, AGC and noise suppression
                if levels is not None:
                    levels.add(primary)
                if flat_watch is not None:
                    flat_watch.add(primary)

                # Primary channel drives WebRTC and wake-word detection.
                audio_chunk = channel_chunks[0]
                # Save raw before any processing
                audio_chunk_unprocessed = channel_chunks[0]
                agc = state.preferences.mic_auto_gain or 0
                ns = state.preferences.mic_noise_suppression or 0

                if agc > 0 or ns > 0:
                    if webrtc is None:
                        webrtc = WebRTCProcessor(agc_level=agc, ns_level=ns)
                    else:
                        webrtc.update_settings(agc, ns)
                    audio_chunk = webrtc.process(audio_chunk)
                    if not audio_chunk:
                        continue

                if state.wake_trace is not None:
                    state.wake_trace.add(time.monotonic(), audio_chunk)

                # A satellite still in its __init__ has no pipeline yet and is skipped
                satellite = state.satellite if hasattr(state.satellite, "pipeline") else None
                # Without Home Assistant only the stop word of a ringing timer is listened for
                if satellite is None and not state.timer_alarm.ringing:
                    continue

                # WAKE WORD
                if wake_words_need_refresh(state, wake_words_refreshed):
                    # Update list of wake word models to process
                    state.wake_words_changed = False
                    wake_words = select_active_wake_words(state)
                    wake_words_refreshed = True

                    apply_sensitivities(state, wake_words)
                    has_oww = any(isinstance(word.model, OpenWakeWord) for word in wake_words)

                    # Sync entity states after threshold values were updated
                    if state.satellite is not None:
                        _LOGGER.debug("Updating WebUI entities with new threshold values")

                        # Wake Word 1
                        if state.satellite.state.sensitivity_1_number_entity is not None:
                            _LOGGER.debug("  → Syncing Wake Word 1 entity to value %.3f", state.wake_word_1_threshold)
                            state.satellite.state.sensitivity_1_number_entity.sync_with_state()
                            _LOGGER.debug("  ✅ Wake Word 1 entity now has value %.3f", state.satellite.state.sensitivity_1_number_entity.value)

                        # Wake Word 2
                        if state.satellite.state.sensitivity_2_number_entity is not None:
                            _LOGGER.debug("  → Syncing Wake Word 2 entity to value %.3f", state.wake_word_2_threshold)
                            state.satellite.state.sensitivity_2_number_entity.sync_with_state()
                            _LOGGER.debug("  ✅ Wake Word 2 entity now has value %.3f", state.satellite.state.sensitivity_2_number_entity.value)

                        # Stop Word
                        if state.satellite.state.stop_sensitivity_number_entity is not None:
                            _LOGGER.debug("  → Syncing Stop Word entity to value %.3f", state.stop_word_threshold)
                            state.satellite.state.stop_sensitivity_number_entity.sync_with_state()
                            _LOGGER.debug("  ✅ Stop Word entity now has value %.3f", state.satellite.state.stop_sensitivity_number_entity.value)

                        _LOGGER.debug("All sensitivity entities synced successfully")

                        # Force push new state to connected Home Assistant instance
                        if state.satellite is not None:
                            try:
                                _LOGGER.debug("Pushing updated state values to Home Assistant")
                                for entity in [
                                    state.satellite.state.sensitivity_1_number_entity,
                                    state.satellite.state.sensitivity_2_number_entity,
                                    state.satellite.state.stop_sensitivity_number_entity,
                                ]:
                                    if entity is not None:
                                        state.satellite.send_messages([NumberStateResponse(key=entity.key, state=entity.value)])  # type: ignore[attr-defined]
                                        _LOGGER.debug("  → Pushed value %.3f for entity %d", entity.value, entity.key)
                            except Exception as e:
                                _LOGGER.debug("Could not push state (no client connected yet): %s", e)

                    # TODO: Save settings: At this moment settings are only saved when changed in the UI. Means that the default value can change while updating since its not saved in preferences.

                    if micro_features is None:
                        micro_features = MicroWakeWordFeatures()

                    if has_oww and (oww_features is None):
                        oww_features = OpenWakeWordFeatures.from_builtin()

                try:
                    # data=ch0 (after WebRTC gain/noise suppression), data2=ch0 before any WebRTC processing
                    audio_chunk_2 = audio_chunk_unprocessed
                    if satellite is not None:
                        satellite.pipeline.handle_audio(audio_chunk, audio_chunk_2)

                    assert micro_features is not None
                    micro_inputs.clear()
                    micro_inputs.extend(micro_features.process_streaming(audio_chunk))

                    wake_word_running = gate_wake_words(wake_words, oww_features, satellite is None or satellite.pipeline.active, wake_word_running)
                    if wake_word_running and satellite is not None:
                        if has_oww:
                            assert oww_features is not None
                            oww_inputs.clear()
                            oww_inputs.extend(oww_features.process_streaming(audio_chunk))

                        now = time.monotonic()
                        detections, last_active = process_wake_words(state, wake_words, micro_inputs, oww_inputs, last_active, now, peaks)
                        for wake_word, detection in detections:
                            _on_wake_word(state, satellite, wake_word, detection, levels)

                    stopped, stop_word_running = process_stop_word(state, micro_inputs, stop_word_running)

                    if stopped and state.stop_word_requests.active and not state.muted:
                        _LOGGER.debug("Stop word detected")
                        state.stop_word_requests.handle_detection()
                except Exception:  # pylint: disable=broad-except
                    _LOGGER.exception("Unexpected error handling audio")
    except Exception:  # pylint: disable=broad-except
        _LOGGER.exception("Unexpected error processing audio, stopping because no audio can be recorded anymore")
        _exit_without_microphone()


# -----------------------------------------------------------------------------


def _on_wake_word(state: ServerState, satellite, wake_word, detection: DetectionResult, levels: Optional[LevelHistory]) -> None:
    """Log the wake word's microphone levels, then wake now or let the arbitration between satellites decide."""
    if state.wake_trace is not None:
        state.wake_trace.event(wake_word.wake_word, time.monotonic(), "own")
    if levels is not None and state.wake_metrics_seconds > 0:
        _LOGGER.info(format_metrics(wake_word.wake_word, detection.score, state.wake_metrics_frame_ms, levels.levels()))
    if state.arbiter is not None and levels is not None:
        score = SCORES[state.arbitration_score](levels.levels(), state.wake_metrics_frame_ms)
        state.arbiter.claim(wake_word.wake_word, score, functools.partial(_wake_if_connected, state, wake_word, detection))
    else:
        satellite.pipeline.wakeup(wake_word, detection)


def _log_near_miss(state: ServerState, levels: LevelHistory, peaks: WakePeaks, peer) -> None:
    """A peer claimed a wake word this satellite did not detect: its own best probability around the claim and its levels up to it."""
    if state.wake_trace is not None:
        state.wake_trace.event(peer.word, peer.t, f"peer:{peer.name}")
    best = peaks.peak(peer.word, peer.t - NEAR_MISS_LOOKBACK_S, time.monotonic())
    prob, threshold = best if best is not None else (None, None)
    _LOGGER.info(format_near_miss(peer.word, prob, threshold, peer.name, peer.score, state.wake_metrics_frame_ms, _levels_until(state, levels, peer.t)))


def _log_solo_miss(state: ServerState, levels: LevelHistory, word: str, probability: float, threshold: float, t: float) -> None:
    """The model peaked over the floor but under the threshold on a word no peer claimed (a claimed one is logged by _log_near_miss)."""
    if state.arbiter is not None and state.arbiter.peer_claimed(word, t - NEAR_MISS_LOOKBACK_S, t + NEAR_MISS_LOOKBACK_S):
        return
    if state.wake_trace is not None:
        state.wake_trace.event(word, t, "solo")
    _LOGGER.info(format_near_miss(word, probability, threshold, None, None, state.wake_metrics_frame_ms, _levels_until(state, levels, t)))


def _weak_probe(state: ServerState, levels: LevelHistory, peaks: WakePeaks, peer) -> Optional[Tuple[float, Callable[[], None]]]:
    """A peer detected `peer.word`: when this satellite's model peaked on it over --arbitration-weak-floor but under its threshold since
    shortly before the claim, the word's score and how to wake that model if the weak claim wins; otherwise None."""
    best = peaks.peak(peer.word, peer.t - NEAR_MISS_LOOKBACK_S, time.monotonic())
    source = peaks.source(peer.word)
    if best is None or source is None or state.muted:
        return None
    probability, threshold = best
    if not state.arbitration_weak_floor <= probability < threshold:
        return None
    history = levels.levels()
    score = SCORES[state.arbitration_score](history, state.wake_metrics_frame_ms)
    if score is None:
        return None
    _LOGGER.info(format_metrics(peer.word, probability, state.wake_metrics_frame_ms, history))
    detection = DetectionResult(source.id, source.slot, probability, threshold)
    return score, functools.partial(_wake_if_connected, state, source.model, detection)


def _levels_until(state: ServerState, levels: LevelHistory, t: float) -> List[int]:
    """The level history without the frames recorded after the monotonic time `t`."""
    history = levels.levels()
    late_frames = int((time.monotonic() - t) * 1000 // state.wake_metrics_frame_ms)
    return history[: len(history) - late_frames] if 0 < late_frames < len(history) else history


def _wake_if_connected(state: ServerState, wake_word, detection: Optional[DetectionResult] = None) -> None:
    """The arbitration's winner starts the conversation, if Home Assistant is still connected when the window ends."""
    if state.satellite is not None:
        state.satellite.pipeline.wakeup(wake_word, detection)


def _float_to_pcm16(samples: np.ndarray, scalar: float) -> bytes:
    """
    Scale float samples in [-1, 1] and convert them to little-endian 16-bit PCM bytes.
    :param samples: Float32 samples of a single channel.
    :param scalar: Gain applied before clipping.
    """
    scaled = samples * scalar
    np.clip(scaled, -1.0, 1.0, out=scaled)
    scaled *= 32767.0
    return scaled.astype("<i2").tobytes()


def _default_input():
    """Default input of the audio server, or None if it reports none (no input devices, or the default is gone)."""
    try:
        return sc.default_microphone()
    except Exception as err:  # pylint: disable=broad-except
        _LOGGER.debug("The audio server reports no usable default input: %r", err)
        return None


def _exit_with_input_devices() -> NoReturn:
    """Log the available input devices and exit, so that Docker or systemd tries again."""
    _LOGGER.error("Available input devices:")
    for line in input_device_lines(split_input_devices(sc.all_microphones(include_loopback=True))):
        _LOGGER.error("%s", line)
    sys.exit(1)


def _exit_without_microphone() -> None:
    """Exit the whole process at once, so that Docker or systemd restarts it with a working microphone."""
    logging.shutdown()
    os._exit(1)  # pylint: disable=protected-access


def run():
    asyncio.run(main())


if __name__ == "__main__":
    run()
