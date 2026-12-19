//! Optional non-blocking UDP/JSON sensorimotor bridge connecting external robots,
//! microcontrollers, or remote physics simulators into `CognitiveRuntime` and
//! [`ActiveInferenceMotorController`].

use std::io::ErrorKind;
use std::net::{SocketAddr, UdpSocket};

use neuroaxis_core::{
    ConceptId, DecoderId, ElectricalChannelValue, ElectricalSignalFrame, LanguageTag,
    MotorActionKind, SensoryFrame, SensoryInput,
};
use serde::{Deserialize, Serialize};

use crate::embodied::{EmbodiedObservation, MotorDecision};
use crate::input_pipeline::{InputPipeline, TextInputPipeline};
use crate::model::WorkspaceError;
use crate::perceptual::{
    AudioRawInput, AudioSpectrogramPipeline, RgbImageFrame, SensorRawInput, SensorTelemetryPipeline,
    VisionFileOrFramePipeline,
};

const UDP_RECV_BUF_BYTES: usize = 65_535;
const UDP_RGB_WIDTH: u32 = 32;
const UDP_RGB_HEIGHT: u32 = 24;

/// JSON packet received from physical sensors or an external simulator over UDP.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareSensorPacket {
    pub seq: u64,
    pub timestamp_ms: u64,
    #[serde(default)]
    pub sensor_channels: Vec<f32>,
    #[serde(default)]
    pub audio_samples: Vec<f32>,
    #[serde(default = "default_audio_sr")]
    pub audio_sample_rate: u32,
    #[serde(default)]
    pub rgb_width: u32,
    #[serde(default)]
    pub rgb_height: u32,
    #[serde(default)]
    pub rgb_pixels: Vec<u8>,
    #[serde(default)]
    pub valence: f32,
    #[serde(default)]
    pub utterance: Option<(String, String)>,
}

fn default_audio_sr() -> u32 {
    8000
}

/// JSON actuator command packet emitted over UDP to motors / external actuators.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareMotorPacket {
    pub epoch: u64,
    pub kind: MotorActionKind,
    pub axes: [f32; 3],
    pub intensity: f32,
    pub expected_free_energy: f32,
    pub target_concept: Option<ConceptId>,
    pub target_label: Option<String>,
    pub reason: String,
}

/// JSON electrical signal frame emitted over UDP to hardware actuators/PWM/GPIO controllers (`M23`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareElectricalPacket {
    pub epoch: u64,
    pub safe_idle_cutoff: bool,
    pub channels: Vec<ElectricalChannelValue>,
    pub source_decoder: DecoderId,
}

impl From<&ElectricalSignalFrame> for HardwareElectricalPacket {
    fn from(frame: &ElectricalSignalFrame) -> Self {
        Self {
            epoch: frame.epoch,
            safe_idle_cutoff: frame.safe_idle_cutoff,
            channels: frame.channels.clone(),
            source_decoder: frame.source_decoder.clone(),
        }
    }
}

/// Non-blocking UDP/JSON bidirectional sensor-motor bridge (`bind_addr <-> remote_addr`).
pub struct UdpSensorMotorBridge {
    socket: UdpSocket,
    remote: SocketAddr,
}

impl UdpSensorMotorBridge {
    /// Binds a non-blocking UDP socket on `bind_addr` targeting `remote_addr`.
    pub fn bind(bind_addr: &str, remote_addr: &str) -> Result<Self, WorkspaceError> {
        let socket = UdpSocket::bind(bind_addr).map_err(|e| {
            WorkspaceError::InvalidConfig(format!("failed binding UDP socket '{bind_addr}': {e}"))
        })?;
        socket.set_nonblocking(true).map_err(|e| {
            WorkspaceError::InvalidConfig(format!("failed setting non-blocking UDP socket: {e}"))
        })?;
        let remote: SocketAddr = remote_addr.parse().map_err(|e| {
            WorkspaceError::InvalidConfig(format!(
                "invalid remote UDP socket address '{remote_addr}': {e}"
            ))
        })?;
        Ok(Self { socket, remote })
    }

    pub fn local_addr(&self) -> Result<SocketAddr, WorkspaceError> {
        self.socket.local_addr().map_err(|e| {
            WorkspaceError::InvalidConfig(format!("failed reading local UDP address: {e}"))
        })
    }

    pub fn remote_addr(&self) -> SocketAddr {
        self.remote
    }

    /// Updates destination remote socket address cleanly at runtime.
    pub fn set_remote_addr(&mut self, remote: SocketAddr) {
        self.remote = remote;
    }

    /// Polls once for a queued [`HardwareSensorPacket`] without blocking (`Ok(None)` if empty).
    pub fn try_recv_sensor_packet(&self) -> Result<Option<HardwareSensorPacket>, WorkspaceError> {
        let mut buf = vec![0u8; UDP_RECV_BUF_BYTES];
        match self.socket.recv_from(&mut buf) {
            Ok((len, _peer)) => {
                let slice = buf
                    .get(..len)
                    .ok_or_else(|| WorkspaceError::Store("truncated UDP packet".to_string()))?;
                let pkt: HardwareSensorPacket = serde_json::from_slice(slice).map_err(|e| {
                    WorkspaceError::Store(format!("invalid HardwareSensorPacket JSON: {e}"))
                })?;
                Ok(Some(pkt))
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => Ok(None),
            Err(e) => Err(WorkspaceError::Store(format!("UDP recv error: {e}"))),
        }
    }

    /// Sends raw JSON bytes of a [`HardwareSensorPacket`] (used by simulators / hardware tests).
    pub fn send_sensor_packet(&self, pkt: &HardwareSensorPacket) -> Result<usize, WorkspaceError> {
        let bytes = serde_json::to_vec(pkt).map_err(|e| {
            WorkspaceError::Store(format!("failed serializing HardwareSensorPacket: {e}"))
        })?;
        self.socket
            .send_to(&bytes, self.remote)
            .map_err(|e| WorkspaceError::Store(format!("UDP send sensor error: {e}")))
    }

    /// Sends a [`HardwareMotorPacket`] JSON datagram to `remote`.
    pub fn send_motor_packet(&self, pkt: &HardwareMotorPacket) -> Result<usize, WorkspaceError> {
        let bytes = serde_json::to_vec(pkt).map_err(|e| {
            WorkspaceError::Store(format!("failed serializing HardwareMotorPacket: {e}"))
        })?;
        self.socket
            .send_to(&bytes, self.remote)
            .map_err(|e| WorkspaceError::Store(format!("UDP send motor error: {e}")))
    }

    /// Polls once for a queued [`HardwareMotorPacket`] without blocking (`Ok(None)` if empty).
    pub fn try_recv_motor_packet(&self) -> Result<Option<HardwareMotorPacket>, WorkspaceError> {
        let mut buf = vec![0u8; UDP_RECV_BUF_BYTES];
        match self.socket.recv_from(&mut buf) {
            Ok((len, _peer)) => {
                let slice = buf
                    .get(..len)
                    .ok_or_else(|| WorkspaceError::Store("truncated UDP motor packet".to_string()))?;
                let pkt: HardwareMotorPacket = serde_json::from_slice(slice).map_err(|e| {
                    WorkspaceError::Store(format!("invalid HardwareMotorPacket JSON: {e}"))
                })?;
                Ok(Some(pkt))
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => Ok(None),
            Err(e) => Err(WorkspaceError::Store(format!("UDP motor recv error: {e}"))),
        }
    }

    /// Sends a [`HardwareElectricalPacket`] JSON datagram to `remote` (`M23`).
    pub fn send_electrical_packet(
        &self,
        pkt: &HardwareElectricalPacket,
    ) -> Result<usize, WorkspaceError> {
        let bytes = serde_json::to_vec(pkt).map_err(|e| {
            WorkspaceError::Store(format!("failed serializing HardwareElectricalPacket: {e}"))
        })?;
        self.socket
            .send_to(&bytes, self.remote)
            .map_err(|e| WorkspaceError::Store(format!("UDP send electrical error: {e}")))
    }

    /// Polls once for a queued [`HardwareElectricalPacket`] without blocking (`Ok(None)` if empty).
    pub fn try_recv_electrical_packet(
        &self,
    ) -> Result<Option<HardwareElectricalPacket>, WorkspaceError> {
        let mut buf = vec![0u8; UDP_RECV_BUF_BYTES];
        match self.socket.recv_from(&mut buf) {
            Ok((len, _peer)) => {
                let slice = buf.get(..len).ok_or_else(|| {
                    WorkspaceError::Store("truncated UDP electrical packet".to_string())
                })?;
                let pkt: HardwareElectricalPacket = serde_json::from_slice(slice).map_err(|e| {
                    WorkspaceError::Store(format!("invalid HardwareElectricalPacket JSON: {e}"))
                })?;
                Ok(Some(pkt))
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => Ok(None),
            Err(e) => Err(WorkspaceError::Store(format!("UDP electrical recv error: {e}"))),
        }
    }
}

/// Encodes a [`HardwareSensorPacket`] through `neuroaxis`'s symmetric per-modality `InputPipeline`s.
pub fn encode_sensor_packet(
    pkt: &HardwareSensorPacket,
    dim: usize,
) -> Result<SensoryInput, WorkspaceError> {
    let mut frames: Vec<SensoryFrame> = Vec::new();

    if pkt.rgb_width > 0 && pkt.rgb_height > 0 && !pkt.rgb_pixels.is_empty() {
        let rgb_frame = RgbImageFrame::new(pkt.rgb_width, pkt.rgb_height, pkt.rgb_pixels.clone())?;
        frames.push(VisionFileOrFramePipeline::new().encode_rgb_frame(&rgb_frame, dim)?);
    }

    if !pkt.sensor_channels.is_empty() {
        frames.push(
            SensorTelemetryPipeline::sensor()
                .encode_frame(SensorRawInput::Snapshot(pkt.sensor_channels.clone()), dim)?,
        );
    }

    if !pkt.audio_samples.is_empty() && pkt.audio_sample_rate > 0 {
        frames.push(AudioSpectrogramPipeline::new().encode_frame(
            AudioRawInput::Waveform {
                samples: pkt.audio_samples.clone(),
                sample_rate: pkt.audio_sample_rate,
            },
            dim,
        )?);
    }

    if let Some((ref lang_code, ref text)) = pkt.utterance {
        let lang = if lang_code.trim().is_empty() {
            LanguageTag::en()
        } else {
            LanguageTag::new(lang_code.trim())
        };
        if !text.trim().is_empty() {
            frames.push(TextInputPipeline::new(lang).encode_frame(text.clone(), dim)?);
        }
    }

    if frames.is_empty() {
        Ok(SensoryInput::Idle)
    } else if frames.len() == 1 {
        Ok(SensoryInput::PerceptualFrame(frames.remove(0)))
    } else {
        Ok(SensoryInput::MultiFrame(frames))
    }
}

/// Downsamples an `RgbImageFrame` to `32x24` when `include_rgb` is set so serialized JSON UDP
/// datagrams stay compact (`< 12 KB`) across loopback and LAN interfaces.
pub fn sensor_packet_from_observation(
    seq: u64,
    obs: &EmbodiedObservation,
    include_rgb: bool,
) -> HardwareSensorPacket {
    let (rgb_width, rgb_height, rgb_pixels) = if include_rgb {
        let ds = downsample_rgb_frame(&obs.rgb_frame, UDP_RGB_WIDTH, UDP_RGB_HEIGHT);
        (ds.width, ds.height, ds.rgb)
    } else {
        (0, 0, Vec::new())
    };

    HardwareSensorPacket {
        seq,
        timestamp_ms: seq.saturating_mul(100),
        sensor_channels: obs.sensor_channels.clone(),
        audio_samples: Vec::new(),
        audio_sample_rate: 8000,
        rgb_width,
        rgb_height,
        rgb_pixels,
        valence: obs.valence,
        utterance: None,
    }
}

/// Converts a [`MotorDecision`] into a serializable [`HardwareMotorPacket`].
pub fn motor_packet_from_decision(decision: &MotorDecision) -> HardwareMotorPacket {
    HardwareMotorPacket {
        epoch: decision.command.epoch,
        kind: decision.command.kind,
        axes: decision.command.axes,
        intensity: decision.command.intensity,
        expected_free_energy: decision.chosen_g,
        target_concept: decision.command.target_concept,
        target_label: decision.command.target_label.clone(),
        reason: decision.command.reason.clone(),
    }
}

/// Decodes the RGB payload carried by `pkt`, falling back to `fallback` if omitted.
pub fn rgb_frame_from_packet(
    pkt: &HardwareSensorPacket,
    fallback: &RgbImageFrame,
) -> Result<RgbImageFrame, WorkspaceError> {
    if pkt.rgb_width > 0 && pkt.rgb_height > 0 && !pkt.rgb_pixels.is_empty() {
        RgbImageFrame::new(pkt.rgb_width, pkt.rgb_height, pkt.rgb_pixels.clone())
    } else {
        Ok(fallback.clone())
    }
}

fn downsample_rgb_frame(src: &RgbImageFrame, dst_w: u32, dst_h: u32) -> RgbImageFrame {
    let sw = src.width.max(1) as usize;
    let sh = src.height.max(1) as usize;
    let dw = dst_w.max(1) as usize;
    let dh = dst_h.max(1) as usize;
    let mut rgb = Vec::with_capacity(dw * dh * 3);
    for dy in 0..dh {
        let sy = ((dy * sh) / dh).min(sh - 1);
        for dx in 0..dw {
            let sx = ((dx * sw) / dw).min(sw - 1);
            let idx = (sy * sw + sx) * 3;
            rgb.push(src.rgb.get(idx).copied().unwrap_or(0));
            rgb.push(src.rgb.get(idx + 1).copied().unwrap_or(0));
            rgb.push(src.rgb.get(idx + 2).copied().unwrap_or(0));
        }
    }
    RgbImageFrame {
        width: dw as u32,
        height: dh as u32,
        rgb,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embodied::{ActiveInferenceMotorController, SimWorld2D};
    use crate::engine::CognitiveEngine;
    use crate::model::{WorkspaceConfig, WorkspaceModel};
    use crate::policy::{ActiveInferencePolicy, PolicyConfig};
    use crate::rim::{RimConfig, RimSpecialistBank};
    use burn::prelude::*;
    use neuroaxis_core::{MotorCommand, RuntimeMemoryStats, ThoughtState};
    use neuroaxis_memory::{AssociativeMemory, SleepConfig};

    #[test]
    fn udp_bridge_loopback_roundtrip() {
        let probe_sock = UdpSocket::bind("127.0.0.1:0").expect("ephemeral bind");
        let port_a = probe_sock.local_addr().expect("addr").port();
        drop(probe_sock);

        let mut world = SimWorld2D::default_arena();
        let brain_bridge =
            UdpSensorMotorBridge::bind("127.0.0.1:0", &format!("127.0.0.1:{port_a}"))
                .expect("brain bind");
        let brain_addr = brain_bridge.local_addr().expect("brain addr");
        let sim_bridge = UdpSensorMotorBridge::bind(
            &format!("127.0.0.1:{port_a}"),
            &brain_addr.to_string(),
        )
        .expect("sim bind");

        let obs = world.build_sensory_input(256).expect("obs");
        let pkt_out = sensor_packet_from_observation(1, &obs, true);
        sim_bridge.send_sensor_packet(&pkt_out).expect("send sensor");

        let pkt_in = brain_bridge
            .try_recv_sensor_packet()
            .expect("recv")
            .expect("expected sensor datagram");
        assert_eq!(pkt_in.seq, 1);
        assert_eq!(pkt_in.rgb_width, UDP_RGB_WIDTH);
        assert_eq!(pkt_in.sensor_channels.len(), 16);

        let sensory_input = encode_sensor_packet(&pkt_in, 256).expect("encode");
        let device = Device::flex();
        let cfg = WorkspaceConfig {
            dim: 256,
            ..Default::default()
        };
        let mut engine = CognitiveEngine::new(
            WorkspaceModel::new(&cfg, &device),
            AssociativeMemory::new(256),
            cfg,
            device.clone(),
        )
        .with_rim_bank(RimSpecialistBank::new(&RimConfig::for_dim(256), &device))
        .with_policy(ActiveInferencePolicy::new(&PolicyConfig::for_dim(256), &device))
        .with_sleep_config(SleepConfig::default());

        let tel = engine.step(sensory_input).expect("engine step");
        let thought = ThoughtState {
            epoch: tel.epoch,
            elapsed_ms: 100,
            step_latency_ms: 2.0,
            preferred_lang: LanguageTag::en(),
            is_idle: false,
            idle_streak: 0,
            sleep_cycles: 0,
            telemetry: tel,
            context_state: engine.context_state().to_vec(),
            memory_stats: RuntimeMemoryStats {
                concept_count: engine.memory().concept_count(),
                nameless_count: engine.memory().nameless_concept_count(),
                episode_count: engine.memory().episode_count(),
                ..Default::default()
            },
        };

        let mut ctrl = ActiveInferenceMotorController::new(256);
        let rgb = rgb_frame_from_packet(&pkt_in, &obs.rgb_frame).expect("rgb");
        let decision = ctrl
            .decide(&thought, &rgb, &pkt_in.sensor_channels, pkt_in.valence, None)
            .expect("decide");
        let motor_pkt = motor_packet_from_decision(&decision);
        brain_bridge
            .send_motor_packet(&motor_pkt)
            .expect("send motor");

        let recv_motor = sim_bridge
            .try_recv_motor_packet()
            .expect("recv motor")
            .expect("expected motor datagram");
        let cmd = MotorCommand {
            epoch: recv_motor.epoch,
            kind: recv_motor.kind,
            target_concept: recv_motor.target_concept,
            target_label: recv_motor.target_label.clone(),
            axes: recv_motor.axes,
            intensity: recv_motor.intensity,
            reason: recv_motor.reason.clone(),
        };
        let outcome = world.apply_motor_command(&cmd);
        assert!(
            outcome.moved_dist > 0.01 || (recv_motor.axes[1].abs() > 0.05),
            "expected agent to move or turn via UDP motor packet: {recv_motor:?}"
        );
    }

    #[test]
    fn udp_bridge_roundtrips_electrical_signal_packet() {
        use crate::decoders::ElectricalSignalDecoder;

        let rx_bridge =
            UdpSensorMotorBridge::bind("127.0.0.1:0", "127.0.0.1:9999").expect("rx bind");
        let rx_addr = rx_bridge.local_addr().expect("rx addr");
        let tx_bridge =
            UdpSensorMotorBridge::bind("127.0.0.1:0", &rx_addr.to_string()).expect("tx bind");

        let mut dec = ElectricalSignalDecoder::default();
        let frame = dec.decode_latent(7, &vec![0.4f32; 64], &vec![0.2f32; 64], false);
        let pkt = HardwareElectricalPacket::from(&frame);
        tx_bridge
            .send_electrical_packet(&pkt)
            .expect("send electrical");

        let recv = rx_bridge
            .try_recv_electrical_packet()
            .expect("recv electrical")
            .expect("expected electrical datagram");
        assert_eq!(recv.epoch, 7);
        assert!(!recv.safe_idle_cutoff);
        assert_eq!(recv.channels.len(), frame.channels.len());
        for (a, b) in recv.channels.iter().zip(frame.channels.iter()) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.mode, b.mode);
            assert!((a.value - b.value).abs() < 1e-6);
        }
    }
}
