//! Timed decoding and exact sample trimming, replaying history for backward seeks.
use crate::Track;
use baka_av3a_core::{
    decoder::{Decoder, PcmFrame},
    model::HyperModel,
    shaping::LsfCodebooks,
};
use std::{collections::VecDeque, sync::Arc};

// Each entry is the exact state BEFORE its packet, including metadata and noise.
// Valid prefixes remain reusable even when a later seek step is cancelled.
pub(crate) struct Checkpoints {
    initial: Decoder,
    pub(crate) exact: bool,
    recent: VecDeque<(usize, Decoder)>,
    // Only fully warmed fast targets. Never evict or seed exact history.
    approximate: VecDeque<(usize, Decoder)>,
}

impl Checkpoints {
    pub(crate) fn new(initial: &Decoder) -> Self {
        Self {
            initial: initial.clone(),
            exact: true,
            recent: VecDeque::new(),
            approximate: VecDeque::new(),
        }
    }

    pub(crate) fn remember(&mut self, cursor: usize, decoder: &Decoder, target: bool) {
        const LIMIT: usize = 16;
        if cursor == 0 || (!target && !cursor.is_multiple_of(64)) {
            return;
        }
        debug_assert_eq!(decoder.decoded_frames(), cursor as u64);
        if let Some(i) = self.recent.iter().position(|(index, _)| *index == cursor) {
            let entry = self.recent.remove(i).unwrap();
            self.recent.push_back(entry);
            return;
        }
        if self.recent.len() == LIMIT {
            self.recent.pop_front();
        }
        self.recent.push_back((cursor, decoder.clone()));
    }

    pub(crate) fn remember_fast(&mut self, cursor: usize, decoder: &Decoder) {
        const LIMIT: usize = 4;
        if self.approximate.iter().any(|(i, _)| *i == cursor) {
            return;
        }
        if self.approximate.len() == LIMIT {
            self.approximate.pop_front();
        }
        self.approximate.push_back((cursor, decoder.clone()));
    }

    pub(crate) fn restore(
        &self,
        current: &Decoder,
        current_cursor: usize,
        target: usize,
        fast: bool,
    ) -> (Decoder, usize, bool) {
        // A seek to EOF can move the public cursor without decoding any packets.
        let position = current.decoded_frames() as usize;
        let (cursor, decoder) = self
            .recent
            .iter()
            .map(|(i, d)| (*i, d))
            .chain(self.exact.then_some((position, current)))
            .filter(|(i, _)| *i <= target)
            .max_by_key(|(i, _)| *i)
            .unwrap_or((0, &self.initial));
        // A fresh decoder has no earlier noise or metadata history. Never
        // publish that branch as an exact checkpoint, even after normal reads.
        const PREROLL: usize = 8;
        if fast && target - cursor > PREROLL {
            // The approximate decoder counts from its cold start. Its public
            // cursor is absolute, and EOF is beyond every valid target.
            // On a tie prefer the saved target for repeatable trimmed PCM.
            let (start, state) = (!self.exact)
                .then_some((current_cursor, current))
                .into_iter()
                .chain(self.approximate.iter().map(|(i, d)| (*i, d)))
                .filter(|(i, _)| (target - PREROLL + 1..=target).contains(i))
                .max_by_key(|(i, _)| *i)
                .unwrap_or((target - PREROLL, &self.initial));
            (state.clone(), start, false)
        } else {
            (decoder.clone(), cursor, true)
        }
    }
}

#[derive(Debug)]
pub enum Error {
    Container(crate::Error),
    Decode(baka_av3a_core::Error),
    Cancelled,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Container(e) => e.fmt(f),
            Self::Decode(e) => e.fmt(f),
            Self::Cancelled => f.write_str("decoding cancelled"),
        }
    }
}
impl std::error::Error for Error {}

#[derive(Clone, Debug)]
pub struct TimedPcm {
    pub packet_index: usize,
    /// Original packet DTS in the MP4 media timescale.
    pub dts: u64,
    /// Samples removed from the start of this packet by seeking.
    pub skipped_samples: u16,
    pub pcm: PcmFrame,
}

pub struct TrackDecoder<'a> {
    track: Track<'a>,
    decoder: Decoder,
    checkpoints: Checkpoints,
    cursor: usize,
}
impl<'a> TrackDecoder<'a> {
    pub fn new(
        track: Track<'a>,
        model: Arc<HyperModel>,
        shaping: Arc<LsfCodebooks>,
    ) -> Result<Self, Error> {
        Self::from_decoder(track, Decoder::new(model, shaping))
    }
    /// Use a fresh decoder configured with optional MCR/HOA assets or a noise seed.
    /// A decoder with prior frames must be reset before starting a new track.
    pub fn from_decoder(track: Track<'a>, decoder: Decoder) -> Result<Self, Error> {
        track.validate_frames().map_err(Error::Container)?;
        if decoder.decoded_frames() != 0 {
            return Err(Error::Decode(baka_av3a_core::Error::Invalid(
                "decoder already has stream history",
            )));
        }
        Ok(Self {
            track,
            checkpoints: Checkpoints::new(&decoder),
            decoder,
            cursor: 0,
        })
    }
    pub fn timescale(&self) -> u32 {
        self.track.timescale
    }
    pub fn next_packet_index(&self) -> usize {
        self.cursor
    }
    pub fn static_metadata(&self) -> Option<&baka_av3a_core::metadata::StaticMetadata> {
        self.decoder.static_metadata()
    }
    pub fn dynamic_metadata(&self) -> Option<&baka_av3a_core::metadata::DynamicMetadata> {
        self.decoder.dynamic_metadata()
    }
    pub fn next_frame(&mut self) -> Result<Option<TimedPcm>, Error> {
        let Some(packet) = self.track.packet(self.cursor) else {
            return Ok(None);
        };
        let pcm = self.decoder.decode(packet.bytes).map_err(Error::Decode)?;
        self.cursor += 1;
        if self.checkpoints.exact {
            self.checkpoints.remember(self.cursor, &self.decoder, false);
        }
        Ok(Some(TimedPcm {
            packet_index: packet.index,
            dts: packet.dts,
            skipped_samples: 0,
            pcm,
        }))
    }
    pub fn seek(&mut self, ticks: u64) -> Result<Option<TimedPcm>, Error> {
        self.seek_with_cancel(ticks, || false)
    }
    /// Interactive seek with at most eight preroll packets and exact sample trimming.
    /// Noise and persistent metadata may differ from sequential playback.
    /// Use `seek` when full decoder history is required.
    pub fn seek_fast(&mut self, ticks: u64) -> Result<Option<TimedPcm>, Error> {
        self.seek_impl(ticks, true, || false)
    }
    /// Restore all filter/noise history by replay, then trim to the target sample.
    /// Cancellation is checked between packets and preserves the previous position.
    /// Media timestamps are used; MP4 edit lists are not applied here.
    pub fn seek_with_cancel(
        &mut self,
        ticks: u64,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TimedPcm>, Error> {
        self.seek_impl(ticks, false, cancelled)
    }
    fn seek_impl(
        &mut self,
        ticks: u64,
        fast: bool,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TimedPcm>, Error> {
        if cancelled() {
            return Err(Error::Cancelled);
        }
        if ticks >= self.track.duration_ticks {
            self.cursor = self.track.packet_count();
            return Ok(None);
        }
        let target = self.track.packet_at(ticks);
        let (mut decoder, mut cursor, exact) =
            self.checkpoints
                .restore(&self.decoder, self.cursor, target.index, fast);
        while cursor < target.index {
            if cancelled() {
                return Err(Error::Cancelled);
            }
            decoder
                .decode(self.track.packet(cursor).unwrap().bytes)
                .map_err(Error::Decode)?;
            cursor += 1;
            if exact && cursor < target.index {
                self.checkpoints.remember(cursor, &decoder, false);
            }
        }
        if cancelled() {
            return Err(Error::Cancelled);
        }
        if exact {
            self.checkpoints.remember(cursor, &decoder, true);
        } else {
            self.checkpoints.remember_fast(cursor, &decoder);
        }
        let mut pcm = decoder.decode(target.bytes).map_err(Error::Decode)?;
        if cancelled() {
            return Err(Error::Cancelled);
        }
        let skip = (u128::from(ticks.saturating_sub(target.dts)) * u128::from(pcm.sample_rate)
            / u128::from(self.track.timescale))
        .min(1024) as u16;
        pcm.samples
            .drain(..usize::from(skip) * usize::from(pcm.channels));
        self.checkpoints.exact = exact;
        self.decoder = decoder;
        self.cursor = target.index + 1;
        Ok(Some(TimedPcm {
            packet_index: target.index,
            dts: target.dts,
            skipped_samples: skip,
            pcm,
        }))
    }
}
