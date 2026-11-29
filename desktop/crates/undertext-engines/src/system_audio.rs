//! What the Mac plays (all apps, speakers or headphones), and that mixed with a microphone.
//!
//! macOS 14.2+ can tap the audio of every running app (a Core Audio "process tap"). The tap
//! is the input of a private aggregate device clocked by the current output device; its IO
//! callback downmixes to mono and hands the samples to `SystemSource`. When the default output
//! changes (headphones plugged in or out) the tap is built again on the new device.
//!
//! The two process-tap functions only exist on macOS 14.2+, so they are looked up at run time
//! (`dlsym`) instead of being linked: the app still starts on macOS 13.
//!
//! `route()` describes the current output and input devices and whether headphones are
//! connected, for the settings window.

use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(target_os = "macos")]
use std::sync::mpsc;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::Arc;
use std::time::Duration;
#[cfg(target_os = "macos")]
use std::time::Instant;

use anyhow::{bail, Result};

use crate::audio::{AudioSource, MicSource, StreamResampler, SR};

/// Output/input devices and whether headphones are connected:
/// {"output":{"name","kind"},"input":{...},"headphones":bool,"inputs":[...],"system_capture":bool}
pub fn route() -> Result<serde_json::Value> {
    #[cfg(target_os = "macos")]
    {
        Ok(mac::route())
    }
    #[cfg(not(target_os = "macos"))]
    {
        bail!("listing audio routes is only implemented on macOS")
    }
}

/// Recording what the Mac plays is possible here (macOS 14.2+).
pub fn system_capture_available() -> bool {
    #[cfg(target_os = "macos")]
    {
        mac::tap_functions().is_some()
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

// --- system audio --------------------------------------------------------------------------

/// Maximum queued audio kept in `pending` before dropping stale samples (500 ms at 16 kHz).
const MAX_PENDING: usize = (SR as usize) / 2;

/// Everything the Mac plays, as 16 kHz mono chunks.
pub struct SystemSource {
    #[cfg(target_os = "macos")]
    tap: Option<mac::Tap>,
    #[cfg(target_os = "macos")]
    output_changed: Arc<AtomicBool>,
    #[cfg(target_os = "macos")]
    _listener: Option<mac::OutputListener>,
    rx: Receiver<Vec<f32>>,
    #[cfg(target_os = "macos")]
    tx: mpsc::Sender<Vec<f32>>,
    resampler: StreamResampler,
    pending: Vec<f32>,
    chunk: usize,
    delivered: usize,
    stop: Arc<AtomicBool>,
    #[cfg(target_os = "macos")]
    restarts: Vec<Instant>,
}

impl SystemSource {
    pub fn open(chunk_ms: u32, stop: Arc<AtomicBool>) -> Result<Self> {
        #[cfg(target_os = "macos")]
        {
            let (tx, rx) = mpsc::channel();
            let tap = mac::Tap::start(tx.clone())?;
            log::info!("recording system audio ({} Hz) from {}", tap.rate, tap.output_name);
            let output_changed = Arc::new(AtomicBool::new(false));
            let listener = mac::OutputListener::new(output_changed.clone(), tap.output_device);
            Ok(Self {
                resampler: StreamResampler::new(tap.rate, SR),
                tap: Some(tap),
                output_changed,
                _listener: listener,
                rx,
                tx,
                pending: Vec::new(),
                chunk: (SR * chunk_ms / 1000) as usize,
                delivered: 0,
                stop,
                restarts: Vec::new(),
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (chunk_ms, stop);
            bail!("recording system audio needs macOS 14.2 or later")
        }
    }

    /// The output device or its sample rate changed: build the tap again on the new one.
    #[cfg(target_os = "macos")]
    fn restart(&mut self) -> Result<()> {
        let now = Instant::now();
        self.restarts.retain(|t| now.duration_since(*t) < Duration::from_secs(60));
        if self.restarts.len() >= 10 {
            bail!("system audio recording stopped: the output device keeps changing");
        }
        self.restarts.push(now);
        let old_rate = self.tap_rate();
        self._listener = None;
        self.tap = None; // stops and removes the old tap first
        let tap = mac::Tap::start(self.tx.clone())?;
        log::info!("output device changed; recording system audio from {} ({} Hz)", tap.output_name, tap.rate);
        if tap.rate != old_rate {
            self.resampler = StreamResampler::new(tap.rate, SR);
        }
        self.pending.clear();
        while self.rx.try_recv().is_ok() {}
        self._listener = mac::OutputListener::new(self.output_changed.clone(), tap.output_device);
        self.tap = Some(tap);
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn tap_rate(&self) -> u32 {
        self.tap.as_ref().map(|t| t.rate).unwrap_or(0)
    }

    /// Check if the output device changed and drain all currently queued blocks from the
    /// channel without blocking, capping backlog so system audio never lags behind real time.
    pub fn drain_pending(&mut self) {
        #[cfg(target_os = "macos")]
        if self.output_changed.swap(false, Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(150));
            if let Err(e) = self.restart() {
                log::error!("{e:#}");
            }
        }
        while let Ok(block) = self.rx.try_recv() {
            let out = self.resampler.process(&block);
            self.pending.extend(out);
        }
        let max_keep = MAX_PENDING.max(self.chunk * 2);
        if self.pending.len() > max_keep {
            let drop_n = self.pending.len() - self.chunk;
            self.pending.drain(..drop_n);
        }
    }

    /// Pop up to one chunk of samples immediately, padding with silence if fewer are ready.
    /// Used by `MixSource` so a silent or paused Mac output never blocks microphone speech.
    pub fn pop_chunk_or_silence(&mut self) -> Vec<f32> {
        self.drain_pending();
        let take = self.pending.len().min(self.chunk);
        let mut out = Vec::with_capacity(self.chunk);
        out.extend(self.pending.drain(..take));
        if out.len() < self.chunk {
            out.resize(self.chunk, 0.0);
        }
        self.delivered += out.len();
        out
    }
}

impl AudioSource for SystemSource {
    fn next_chunk(&mut self) -> Option<Vec<f32>> {
        while self.pending.len() < self.chunk {
            if self.stop.load(Ordering::SeqCst) {
                return None;
            }
            #[cfg(target_os = "macos")]
            if self.output_changed.swap(false, Ordering::SeqCst) {
                // let the new device settle before tapping it
                std::thread::sleep(Duration::from_millis(150));
                if let Err(e) = self.restart() {
                    log::error!("{e:#}");
                    return None;
                }
            }
            match self.rx.recv_timeout(Duration::from_millis(200)) {
                Ok(block) => {
                    let out = self.resampler.process(&block);
                    self.pending.extend(out);
                    self.drain_pending();
                }
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => return None,
            }
        }
        let rest = self.pending.split_off(self.chunk);
        let chunk = std::mem::replace(&mut self.pending, rest);
        self.delivered += chunk.len();
        Some(chunk)
    }

    fn position_s(&self) -> f64 {
        self.delivered as f64 / SR as f64
    }
}

// --- system audio + microphone ---------------------------------------------------------------

/// What the Mac plays plus a microphone, mixed into one stream.
///
/// With speakers the microphone also hears what the speakers play, so while the Mac is
/// playing something the microphone is turned down (`duck`) and the same words are not
/// recognized twice. With headphones nothing leaks into the microphone and both are kept.
pub struct MixSource {
    system: SystemSource,
    mic: MicSource,
    duck: bool,
    /// Samples left during which the microphone stays turned down after the Mac went quiet.
    hold: usize,
    delivered: usize,
    chunk_duration: Duration,
    stop: Arc<AtomicBool>,
}

/// Level (RMS) above which the Mac counts as playing something.
const PLAYING_RMS: f32 = 0.004;
/// Microphone gain while the Mac plays through the speakers (about -26 dB).
const DUCK_GAIN: f32 = 0.05;
/// How long the microphone stays turned down after the Mac went quiet (echo tail).
const HOLD_MS: usize = 300;

impl MixSource {
    /// `speakers`: the Mac plays through its speakers (turn the microphone down while it plays).
    pub fn open(mic_device: &str, speakers: bool, chunk_ms: u32, stop: Arc<AtomicBool>) -> Result<Self> {
        // Open the microphone first: on Bluetooth headsets (AirPods), opening the input stream
        // switches the device from A2DP (48 kHz) to HFP/SCO (24/16 kHz). Opening SystemSource
        // afterwards ensures the aggregate device and tap see the post-switch format.
        let mic = MicSource::open(mic_device, chunk_ms, stop.clone())?;
        let system = SystemSource::open(chunk_ms, stop.clone())?;
        log::info!("mixing system audio with {}{}", mic.device_name, if speakers { " (turned down while the Mac plays)" } else { "" });
        Ok(Self {
            system,
            mic,
            duck: speakers,
            hold: 0,
            delivered: 0,
            chunk_duration: Duration::from_millis(chunk_ms as u64),
            stop,
        })
    }
}

fn rms(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
}

/// Mix one chunk of each: the microphone turned down while the Mac plays (if `duck`).
fn mix(sys: &[f32], mic: &[f32], duck: bool, hold: &mut usize) -> Vec<f32> {
    let gain = if duck {
        if rms(sys) > PLAYING_RMS {
            *hold = SR as usize * HOLD_MS / 1000;
        } else {
            *hold = hold.saturating_sub(sys.len());
        }
        if *hold > 0 { DUCK_GAIN } else { 1.0 }
    } else {
        1.0
    };
    (0..sys.len().max(mic.len()))
        .map(|i| {
            let v = sys.get(i).copied().unwrap_or(0.0) + gain * mic.get(i).copied().unwrap_or(0.0);
            v.clamp(-1.0, 1.0)
        })
        .collect()
}

impl AudioSource for MixSource {
    fn next_chunk(&mut self) -> Option<Vec<f32>> {
        if self.stop.load(Ordering::SeqCst) {
            return None;
        }
        // Pace by the microphone (bounded to chunk_duration + 50 ms so a Bluetooth profile
        // switch never blocks system audio), then take whatever system audio is ready without
        // blocking. Neither stream can ever starve or queue up behind the other.
        let wait = self.chunk_duration + Duration::from_millis(50);
        let mic = self.mic.poll_chunk(wait)?;
        let sys = self.system.pop_chunk_or_silence();
        let out = mix(&sys, &mic, self.duck, &mut self.hold);
        self.delivered += out.len();
        Some(out)
    }

    fn position_s(&self) -> f64 {
        self.delivered as f64 / SR as f64
    }
}

// --- macOS ----------------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod mac {
    use std::ffi::{c_void, CStr};
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::sync::{Arc, OnceLock};

    use anyhow::{anyhow, bail, Result};
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2::AllocAnyThread;
    use objc2_core_audio::*;
    use objc2_core_audio_types::{
        kAudioFormatFlagIsFloat, kAudioFormatFlagIsNonInterleaved, kAudioFormatLinearPCM, AudioBuffer, AudioBufferList,
        AudioStreamBasicDescription, AudioTimeStamp,
    };
    use objc2_core_foundation::{CFDictionary, CFRetained, CFString};
    use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSString, NSUUID};

    // ---- small Core Audio helpers ----

    fn addr(selector: u32, scope: u32) -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress { mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain }
    }

    /// A fixed-size property value.
    fn get<T: Copy>(object: AudioObjectID, selector: u32, scope: u32, initial: T) -> Option<T> {
        let mut a = addr(selector, scope);
        let mut value = initial;
        let mut size = std::mem::size_of::<T>() as u32;
        let err = unsafe {
            AudioObjectGetPropertyData(
                object,
                NonNull::from(&mut a),
                0,
                std::ptr::null(),
                NonNull::from(&mut size),
                NonNull::from(&mut value).cast(),
            )
        };
        (err == 0).then_some(value)
    }

    /// A CFString property (name, UID).
    fn get_string(object: AudioObjectID, selector: u32) -> Option<String> {
        let mut a = addr(selector, kAudioObjectPropertyScopeGlobal);
        let mut value: *const CFString = std::ptr::null();
        let mut size = std::mem::size_of::<*const CFString>() as u32;
        let err = unsafe {
            AudioObjectGetPropertyData(
                object,
                NonNull::from(&mut a),
                0,
                std::ptr::null(),
                NonNull::from(&mut size),
                NonNull::from(&mut value).cast(),
            )
        };
        if err != 0 {
            return None;
        }
        // the caller owns the returned string
        let s = unsafe { CFRetained::from_raw(NonNull::new(value as *mut CFString)?) };
        Some(s.to_string())
    }

    fn all_devices() -> Vec<AudioObjectID> {
        let mut a = addr(kAudioHardwarePropertyDevices, kAudioObjectPropertyScopeGlobal);
        let mut size = 0u32;
        let system = kAudioObjectSystemObject as AudioObjectID;
        if unsafe { AudioObjectGetPropertyDataSize(system, NonNull::from(&mut a), 0, std::ptr::null(), NonNull::from(&mut size)) } != 0 {
            return Vec::new();
        }
        let mut ids = vec![0 as AudioObjectID; size as usize / std::mem::size_of::<AudioObjectID>()];
        if ids.is_empty() {
            return ids;
        }
        let err = unsafe {
            AudioObjectGetPropertyData(
                system,
                NonNull::from(&mut a),
                0,
                std::ptr::null(),
                NonNull::from(&mut size),
                NonNull::new(ids.as_mut_ptr()).unwrap().cast(),
            )
        };
        if err != 0 {
            return Vec::new();
        }
        ids.truncate(size as usize / std::mem::size_of::<AudioObjectID>());
        ids
    }

    /// Number of input (or output) channels of a device.
    fn channels(device: AudioObjectID, input: bool) -> u32 {
        let scope = if input { kAudioObjectPropertyScopeInput } else { kAudioObjectPropertyScopeOutput };
        let mut a = addr(kAudioDevicePropertyStreamConfiguration, scope);
        let mut size = 0u32;
        if unsafe { AudioObjectGetPropertyDataSize(device, NonNull::from(&mut a), 0, std::ptr::null(), NonNull::from(&mut size)) } != 0
            || (size as usize) < std::mem::size_of::<AudioBufferList>()
        {
            return 0;
        }
        // AudioBufferList has a variable number of buffers: an 8-byte aligned buffer of that size
        let mut storage = vec![0u64; (size as usize).div_ceil(8)];
        let list = storage.as_mut_ptr() as *mut AudioBufferList;
        let err = unsafe {
            AudioObjectGetPropertyData(device, NonNull::from(&mut a), 0, std::ptr::null(), NonNull::from(&mut size), NonNull::new(list).unwrap().cast())
        };
        if err != 0 {
            return 0;
        }
        unsafe {
            let n = (*list).mNumberBuffers as usize;
            let first = std::ptr::addr_of!((*list).mBuffers) as *const AudioBuffer;
            (0..n).map(|i| (*first.add(i)).mNumberChannels).sum()
        }
    }

    fn four_cc(s: &[u8; 4]) -> u32 {
        u32::from_be_bytes(*s)
    }

    /// The kind of device, in the words the settings window uses.
    fn kind(device: AudioObjectID, input: bool) -> &'static str {
        let transport = get(device, kAudioDevicePropertyTransportType, kAudioObjectPropertyScopeGlobal, 0u32).unwrap_or(0);
        match transport {
            t if t == kAudioDeviceTransportTypeBluetooth || t == kAudioDeviceTransportTypeBluetoothLE => "bluetooth",
            t if t == kAudioDeviceTransportTypeUSB => "usb",
            t if t == kAudioDeviceTransportTypeVirtual || t == kAudioDeviceTransportTypeAggregate || t == kAudioDeviceTransportTypeAutoAggregate => "virtual",
            t if t == kAudioDeviceTransportTypeHDMI || t == kAudioDeviceTransportTypeDisplayPort => "display",
            t if t == kAudioDeviceTransportTypeAirPlay => "airplay",
            t if t == kAudioDeviceTransportTypeBuiltIn => {
                if input {
                    return "builtin";
                }
                // the built-in output is either the speakers or the headphone jack
                let source = get(device, kAudioDevicePropertyDataSource, kAudioObjectPropertyScopeOutput, 0u32).unwrap_or(0);
                if source == four_cc(b"hdpn") { "headphones" } else { "speakers" }
            }
            _ => "other",
        }
    }

    fn default_device(input: bool) -> AudioObjectID {
        let selector = if input { kAudioHardwarePropertyDefaultInputDevice } else { kAudioHardwarePropertyDefaultOutputDevice };
        get(kAudioObjectSystemObject as AudioObjectID, selector, kAudioObjectPropertyScopeGlobal, kAudioObjectUnknown).unwrap_or(kAudioObjectUnknown)
    }

    fn describe(device: AudioObjectID, input: bool) -> serde_json::Value {
        serde_json::json!({ "name": get_string(device, kAudioObjectPropertyName).unwrap_or_default(), "kind": kind(device, input) })
    }

    pub fn route() -> serde_json::Value {
        let out = default_device(false);
        let inputs: Vec<_> = all_devices().into_iter().filter(|d| channels(*d, true) > 0).map(|d| describe(d, true)).collect();
        let out_kind = kind(out, false);
        serde_json::json!({
            "output": describe(out, false),
            "input": describe(default_device(true), true),
            "headphones": matches!(out_kind, "bluetooth" | "headphones" | "usb"),
            "inputs": inputs,
            "system_capture": tap_functions().is_some(),
        })
    }

    // ---- process tap (macOS 14.2+, looked up at run time) ----

    type CreateTap = unsafe extern "C-unwind" fn(Option<&CATapDescription>, *mut AudioObjectID) -> i32;
    type DestroyTap = unsafe extern "C-unwind" fn(AudioObjectID) -> i32;

    pub fn tap_functions() -> Option<(CreateTap, DestroyTap)> {
        static FNS: OnceLock<Option<(usize, usize)>> = OnceLock::new();
        let (c, d) = (*FNS.get_or_init(|| unsafe {
            let c = libc::dlsym(libc::RTLD_DEFAULT, c"AudioHardwareCreateProcessTap".as_ptr());
            let d = libc::dlsym(libc::RTLD_DEFAULT, c"AudioHardwareDestroyProcessTap".as_ptr());
            (!c.is_null() && !d.is_null()).then_some((c as usize, d as usize))
        }))?;
        unsafe { Some((std::mem::transmute::<usize, CreateTap>(c), std::mem::transmute::<usize, DestroyTap>(d))) }
    }

    /// What the IO callback needs: where to send the samples and the stream layout.
    struct CallbackState {
        tx: mpsc::Sender<Vec<f32>>,
        interleaved: bool,
    }

    /// A running tap: the tap, the aggregate device it feeds and the IO callback.
    pub struct Tap {
        tap_id: AudioObjectID,
        aggregate_id: AudioObjectID,
        proc_id: AudioDeviceIOProcID,
        state: *mut CallbackState,
        destroy_tap: DestroyTap,
        pub rate: u32,
        pub output_device: AudioObjectID,
        pub output_name: String,
    }

    // the raw pointers are only used to tear down from whichever thread drops the source
    unsafe impl Send for Tap {}

    fn cstr_ns(s: &CStr) -> Retained<NSString> {
        NSString::from_str(s.to_str().unwrap_or_default())
    }

    fn obj<T: objc2::Message>(v: &Retained<T>) -> &AnyObject {
        // every Objective-C object is an AnyObject
        unsafe { &*(Retained::as_ptr(v) as *const AnyObject) }
    }

    impl Tap {
        pub fn start(tx: mpsc::Sender<Vec<f32>>) -> Result<Tap> {
            let (create_tap, destroy_tap) = tap_functions().ok_or_else(|| anyhow!("recording system audio needs macOS 14.2 or later"))?;
            let mut tap = Tap {
                tap_id: kAudioObjectUnknown,
                aggregate_id: kAudioObjectUnknown,
                proc_id: None,
                state: std::ptr::null_mut(),
                destroy_tap,
                rate: 0,
                output_device: kAudioObjectUnknown,
                output_name: String::new(),
            };
            unsafe {
                // everything every app plays, mixed to stereo; the apps keep playing normally
                let exclude: Retained<NSArray<NSNumber>> = NSArray::new();
                let desc = CATapDescription::initStereoGlobalTapButExcludeProcesses(CATapDescription::alloc(), &exclude);
                let uuid = NSUUID::new();
                desc.setUUID(&uuid);
                desc.setName(&NSString::from_str("UnderText"));
                desc.setPrivate(true);
                desc.setMuteBehavior(CATapMuteBehavior::Unmuted);
                let err = create_tap(Some(&desc), &mut tap.tap_id);
                if err != 0 {
                    bail!("could not create the system audio tap ({err})");
                }

                let mut asbd: AudioStreamBasicDescription = std::mem::zeroed();
                asbd = get(tap.tap_id, kAudioTapPropertyFormat, kAudioObjectPropertyScopeGlobal, asbd)
                    .ok_or_else(|| anyhow!("unexpected system audio format (no format)"))?;
                if asbd.mFormatID != kAudioFormatLinearPCM || asbd.mFormatFlags & kAudioFormatFlagIsFloat == 0 || asbd.mBitsPerChannel != 32 {
                    bail!("unexpected system audio format ({} bit)", asbd.mBitsPerChannel);
                }
                tap.rate = asbd.mSampleRate.round() as u32;

                // a private aggregate device clocked by the current output, with the tap as input
                let output = default_device(false);
                tap.output_device = output;
                tap.output_name = get_string(output, kAudioObjectPropertyName).unwrap_or_default();
                let sub_tap: Retained<NSDictionary<NSString, AnyObject>> = NSDictionary::from_slices(
                    &[&*cstr_ns(kAudioSubTapUIDKey), &*cstr_ns(kAudioSubTapDriftCompensationKey)],
                    &[obj(&uuid.UUIDString()), obj(&NSNumber::new_bool(true))],
                );
                let keys = [
                    cstr_ns(kAudioAggregateDeviceNameKey),
                    cstr_ns(kAudioAggregateDeviceUIDKey),
                    cstr_ns(kAudioAggregateDeviceIsPrivateKey),
                    cstr_ns(kAudioAggregateDeviceIsStackedKey),
                    cstr_ns(kAudioAggregateDeviceTapAutoStartKey),
                    cstr_ns(kAudioAggregateDeviceTapListKey),
                ];
                let name = NSString::from_str("UnderText system audio");
                let uid = NSUUID::new().UUIDString();
                let yes = NSNumber::new_bool(true);
                let no = NSNumber::new_bool(false);
                let taps = NSArray::from_retained_slice(&[sub_tap]);
                let values = [obj(&name), obj(&uid), obj(&yes), obj(&no), obj(&yes), obj(&taps)];
                let key_refs: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
                let description: Retained<NSDictionary<NSString, AnyObject>> = NSDictionary::from_slices(&key_refs, &values);
                // NSDictionary and CFDictionary are the same object ("toll-free bridged")
                let cf: &CFDictionary = &*(Retained::as_ptr(&description) as *const CFDictionary);
                let err = AudioHardwareCreateAggregateDevice(cf, NonNull::from(&mut tap.aggregate_id));
                if err != 0 {
                    bail!("could not create the capture device ({err})");
                }
                if let Some(agg_rate) = get(tap.aggregate_id, kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal, 0.0f64) {
                    let agg_rate = agg_rate.round() as u32;
                    if agg_rate > 0 {
                        tap.rate = agg_rate;
                    }
                }

                tap.state = Box::into_raw(Box::new(CallbackState {
                    tx,
                    interleaved: asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved == 0,
                }));
                let err = AudioDeviceCreateIOProcID(tap.aggregate_id, Some(io_proc), tap.state as *mut c_void, NonNull::from(&mut tap.proc_id));
                if err != 0 {
                    bail!("could not start recording ({err})");
                }
                let err = AudioDeviceStart(tap.aggregate_id, tap.proc_id);
                if err != 0 {
                    bail!("could not start recording ({err})");
                }
            }
            Ok(tap)
        }
    }

    impl Drop for Tap {
        fn drop(&mut self) {
            unsafe {
                if self.proc_id.is_some() {
                    AudioDeviceStop(self.aggregate_id, self.proc_id);
                    AudioDeviceDestroyIOProcID(self.aggregate_id, self.proc_id);
                }
                if self.aggregate_id != kAudioObjectUnknown {
                    AudioHardwareDestroyAggregateDevice(self.aggregate_id);
                }
                if self.tap_id != kAudioObjectUnknown {
                    (self.destroy_tap)(self.tap_id);
                }
                // the IO proc is stopped and destroyed: nothing uses the state any more
                if !self.state.is_null() {
                    drop(Box::from_raw(self.state));
                }
            }
        }
    }

    /// Core Audio's IO callback (a real-time thread): downmix to mono and pass it on.
    unsafe extern "C-unwind" fn io_proc(
        _device: AudioObjectID,
        _now: NonNull<AudioTimeStamp>,
        input: NonNull<AudioBufferList>,
        _input_time: NonNull<AudioTimeStamp>,
        _output: NonNull<AudioBufferList>,
        _output_time: NonNull<AudioTimeStamp>,
        client: *mut c_void,
    ) -> i32 {
        let state = &*(client as *const CallbackState);
        let list = input.as_ptr();
        let n = (*list).mNumberBuffers as usize;
        if n == 0 {
            return 0;
        }
        let first = std::ptr::addr_of!((*list).mBuffers) as *const AudioBuffer;
        let mono: Vec<f32> = if state.interleaved {
            let b = &*first;
            if b.mData.is_null() {
                return 0;
            }
            let ch = (b.mNumberChannels as usize).max(1);
            let s = std::slice::from_raw_parts(b.mData as *const f32, b.mDataByteSize as usize / 4);
            s.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect()
        } else {
            let planes: Vec<&[f32]> = (0..n)
                .map(|i| &*first.add(i))
                .filter(|b| !b.mData.is_null())
                .map(|b| std::slice::from_raw_parts(b.mData as *const f32, b.mDataByteSize as usize / 4))
                .collect();
            let Some(frames) = planes.iter().map(|p| p.len()).min() else { return 0 };
            let k = planes.len().max(1) as f32;
            (0..frames).map(|i| planes.iter().map(|p| p[i]).sum::<f32>() / k).collect()
        };
        let _ = state.tx.send(mono);
        0
    }

    // ---- default output and sample rate changes ----

    /// Sets a flag when the default output device changes (headphones plugged in or out)
    /// or when the active output device changes its sample rate (e.g. AirPods switching
    /// between A2DP 48 kHz and HFP 24/16 kHz).
    pub struct OutputListener {
        flag: *const AtomicBool,
        output_device: AudioObjectID,
        has_rate_listener: bool,
    }

    unsafe impl Send for OutputListener {}

    unsafe extern "C-unwind" fn output_changed(
        _object: AudioObjectID,
        _count: u32,
        _addresses: NonNull<AudioObjectPropertyAddress>,
        client: *mut c_void,
    ) -> i32 {
        (*(client as *const AtomicBool)).store(true, Ordering::SeqCst);
        0
    }

    impl OutputListener {
        pub fn new(flag: Arc<AtomicBool>, output_device: AudioObjectID) -> Option<Self> {
            let flag = Arc::into_raw(flag);
            let mut a = addr(kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeGlobal);
            let err = unsafe {
                AudioObjectAddPropertyListener(kAudioObjectSystemObject as AudioObjectID, NonNull::from(&mut a), Some(output_changed), flag as *mut c_void)
            };
            if err != 0 {
                unsafe { drop(Arc::from_raw(flag)) };
                return None;
            }
            let mut has_rate_listener = false;
            if output_device != kAudioObjectUnknown {
                let mut rate_addr = addr(kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal);
                let rate_err = unsafe {
                    AudioObjectAddPropertyListener(output_device, NonNull::from(&mut rate_addr), Some(output_changed), flag as *mut c_void)
                };
                has_rate_listener = rate_err == 0;
            }
            Some(Self { flag, output_device, has_rate_listener })
        }
    }

    impl Drop for OutputListener {
        fn drop(&mut self) {
            let mut a = addr(kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeGlobal);
            unsafe {
                AudioObjectRemovePropertyListener(kAudioObjectSystemObject as AudioObjectID, NonNull::from(&mut a), Some(output_changed), self.flag as *mut c_void);
                if self.has_rate_listener && self.output_device != kAudioObjectUnknown {
                    let mut rate_addr = addr(kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal);
                    AudioObjectRemovePropertyListener(self.output_device, NonNull::from(&mut rate_addr), Some(output_changed), self.flag as *mut c_void);
                }
                drop(Arc::from_raw(self.flag));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mic_turned_down_only_while_the_mac_plays_through_speakers() {
        let loud = vec![0.1f32; 1600];
        let quiet = vec![0.0f32; 1600];
        let mic = vec![0.2f32; 1600];
        let mut hold = 0;
        // speakers, Mac playing: microphone at DUCK_GAIN
        assert!((mix(&loud, &mic, true, &mut hold)[0] - (0.1 + 0.2 * DUCK_GAIN)).abs() < 1e-6);
        // Mac just went quiet: still turned down for HOLD_MS (300 ms = 3 chunks of 100 ms)
        assert!((mix(&quiet, &mic, true, &mut hold)[0] - 0.2 * DUCK_GAIN).abs() < 1e-6);
        mix(&quiet, &mic, true, &mut hold);
        mix(&quiet, &mic, true, &mut hold);
        assert!((mix(&quiet, &mic, true, &mut hold)[0] - 0.2).abs() < 1e-6);
        // headphones: never turned down
        let mut hold = 0;
        assert!((mix(&loud, &mic, false, &mut hold)[0] - 0.3).abs() < 1e-6);
        // never clips
        assert_eq!(mix(&vec![0.9; 4], &vec![0.9; 4], false, &mut 0)[0], 1.0);
    }
}
