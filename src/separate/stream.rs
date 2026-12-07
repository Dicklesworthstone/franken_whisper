//! Bounded DTLN framing and overlap-add on the original sample timeline.

use super::{BLOCK_LEN, BLOCK_SHIFT};
use crate::error::{FwError, FwResult};

const READ_SAMPLES: usize = 8_192;

#[derive(Debug)]
pub(crate) struct SeparationStats {
    pub(crate) input_rms: f64,
    pub(crate) output_rms: f64,
    pub(crate) output_samples: usize,
}

pub(super) fn stream_dtln_frames(
    samples: usize,
    mut read: impl FnMut(usize, &mut [f32]) -> FwResult<()>,
    mut decode: impl FnMut(&[f32]) -> FwResult<[f32; BLOCK_LEN]>,
    mut emit: impl FnMut(&[f32]) -> FwResult<()>,
    checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<SeparationStats> {
    checkpoint()?;
    let mut input_energy = 0.0;
    let mut output_energy = 0.0;
    let mut output_samples = 0;
    let mut publish = |chunk: &[f32]| -> FwResult<()> {
        for &sample in chunk {
            output_energy += f64::from(sample).powi(2);
        }
        // Squared finite f32 samples fit in f64 even for a usize-sized stream.
        // Reject an invalid hop before the WAV writer can sanitize it to silence.
        if !output_energy.is_finite() {
            return Err(FwError::InvalidRequest(
                "dtln: separation produced non-finite PCM".to_owned(),
            ));
        }
        emit(chunk)?;
        output_samples += chunk.len();
        Ok(())
    };

    let mut input = vec![0.0; READ_SAMPLES + BLOCK_LEN];
    let mut overlap = [0.0; BLOCK_LEN];
    let mut carry = 0;
    let mut offset = 0;
    while offset < samples {
        let count = READ_SAMPLES.min(samples - offset);
        let chunk = &mut input[carry..carry + count];
        read(offset, chunk)?;
        for &sample in chunk.iter() {
            input_energy += f64::from(sample).powi(2);
        }
        if !input_energy.is_finite() {
            return Err(FwError::InvalidRequest(
                "dtln: input contains non-finite PCM".to_owned(),
            ));
        }
        let available = carry + count;
        let mut start = 0;
        while available - start >= BLOCK_LEN {
            checkpoint()?;
            let decoded = decode(&input[start..start + BLOCK_LEN])?;
            for (sum, sample) in overlap.iter_mut().zip(decoded) {
                *sum += sample;
            }
            // Later frames cannot change this hop.
            publish(&overlap[..BLOCK_SHIFT])?;
            overlap.copy_within(BLOCK_SHIFT.., 0);
            overlap[BLOCK_LEN - BLOCK_SHIFT..].fill(0.0);
            start += BLOCK_SHIFT;
        }
        input.copy_within(start..available, 0);
        carry = available - start;
        offset += count;
    }
    if samples >= BLOCK_LEN {
        // Flush the remaining contributions after the final complete frame.
        // Samples following it count toward input RMS but never form a frame.
        publish(&overlap[..BLOCK_LEN - BLOCK_SHIFT])?;
    }
    checkpoint()?;
    Ok(SeparationStats {
        input_rms: (input_energy / samples.max(1) as f64).sqrt(),
        output_rms: (output_energy / output_samples.max(1) as f64).sqrt(),
        output_samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stateful_frame(frame: &[f32], state: &mut f32) -> [f32; BLOCK_LEN] {
        *state = *state * 0.75 + frame[BLOCK_LEN - 1] * 0.25;
        std::array::from_fn(|i| frame[i] * 0.5 + *state)
    }

    #[test]
    fn streamed_frames_match_resident_overlap_add_and_rms_bit_for_bit() {
        let lengths = [
            0,
            1,
            BLOCK_LEN - 1,
            BLOCK_LEN,
            BLOCK_LEN + 1,
            READ_SAMPLES - 1,
            READ_SAMPLES,
            READ_SAMPLES + 1,
            3 * READ_SAMPLES + 91,
        ];
        for len in lengths {
            let input: Vec<f32> = (0..len).map(|i| (i % 631) as f32 / 632.0 - 0.5).collect();
            let mut expected = Vec::new();
            let mut state = 0.0;
            for (i, frame) in input.windows(BLOCK_LEN).step_by(BLOCK_SHIFT).enumerate() {
                let start = i * BLOCK_SHIFT;
                expected.resize(start + BLOCK_LEN, 0.0f32);
                for (sum, value) in expected[start..]
                    .iter_mut()
                    .zip(stateful_frame(frame, &mut state))
                {
                    *sum += value;
                }
            }

            let mut next_read = 0;
            let mut state = 0.0;
            let mut actual = Vec::new();
            let stats = stream_dtln_frames(
                len,
                |offset, chunk| {
                    assert_eq!(offset, next_read);
                    assert!(chunk.len() <= READ_SAMPLES);
                    next_read += chunk.len();
                    chunk.copy_from_slice(&input[offset..next_read]);
                    Ok(())
                },
                |frame| Ok(stateful_frame(frame, &mut state)),
                |chunk| {
                    actual.extend_from_slice(chunk);
                    Ok(())
                },
                &|| Ok(()),
            )
            .unwrap();
            assert_eq!(next_read, len);
            assert_eq!(actual, expected);
            assert_eq!(stats.output_samples, expected.len());
            let rms = |s: &[f32]| {
                if s.is_empty() {
                    return 0.0;
                }
                let energy = s.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
                (energy / s.len() as f64).sqrt()
            };
            assert_eq!(stats.input_rms.to_bits(), rms(&input).to_bits());
            assert_eq!(stats.output_rms.to_bits(), rms(&expected).to_bits());
        }
    }

    #[test]
    fn non_finite_input_in_the_unframed_tail_cannot_skew_energy() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let error = stream_dtln_frames(
                BLOCK_LEN + 1,
                |_, chunk| {
                    chunk[BLOCK_LEN] = value;
                    Ok(())
                },
                |_| panic!("invalid input should be rejected before decoding"),
                |_| panic!("invalid input should never be emitted"),
                &|| Ok(()),
            )
            .unwrap_err();
            assert!(matches!(error, FwError::InvalidRequest(_)));
        }
    }

    #[test]
    fn overlapping_finite_frames_cannot_publish_an_overflowed_hop() {
        let mut emitted = Vec::new();
        let error = stream_dtln_frames(
            BLOCK_LEN + BLOCK_SHIFT,
            |_, _| Ok(()),
            |_| Ok([f32::MAX; BLOCK_LEN]),
            |chunk| {
                emitted.extend_from_slice(chunk);
                Ok(())
            },
            &|| Ok(()),
        )
        .unwrap_err();
        assert!(matches!(error, FwError::InvalidRequest(_)));
        assert_eq!(emitted, [f32::MAX; BLOCK_SHIFT]);
    }

    #[test]
    fn long_recording_publishes_the_first_hop_before_reading_more_audio() {
        let mut reads = Vec::new();
        let mut frames = 0;
        let error = stream_dtln_frames(
            3 * 60 * 60 * 16_000,
            |offset, chunk| {
                reads.push((offset, chunk.len()));
                chunk.fill(0.25);
                Ok(())
            },
            |frame| {
                frames += 1;
                Ok(std::array::from_fn(|i| frame[i]))
            },
            |chunk| {
                assert_eq!(chunk, &[0.25; BLOCK_SHIFT]);
                Err(FwError::Cancelled("output consumer stopped".to_owned()))
            },
            &|| Ok(()),
        )
        .unwrap_err();
        assert!(matches!(error, FwError::Cancelled(_)));
        assert_eq!(reads, [(0, READ_SAMPLES)]);
        assert_eq!(frames, 1);
    }
}
