/// Equally spaced peak amplitudes of the trimmed, conditioned 16 kHz input.
/// Each sample contributes to exactly one bin, including the final sample.
pub(super) fn waveform_peaks(samples: &[f32]) -> Vec<f32> {
    let bins = samples.len().min(96);
    if bins == 0 {
        return Vec::new();
    }

    // floor(len * i / bins), without overflowing the sample index.
    let width = samples.len() / bins;
    let remainder = samples.len() % bins;
    let boundary = |i: usize| i * width + i * remainder / bins;
    (0..bins)
        .map(|i| {
            samples[boundary(i)..boundary(i + 1)]
                .iter()
                .copied()
                .filter(|sample| sample.is_finite())
                .fold(0.0_f32, |peak, sample| peak.max(sample.abs()))
                .min(1.0)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::waveform_peaks;

    #[test]
    fn empty_and_short_signals_preserve_silence_and_clip_to_full_scale() {
        assert!(waveform_peaks(&[]).is_empty());
        assert_eq!(
            waveform_peaks(&[0.0, -0.25, f32::NAN, f32::INFINITY, 1.5]),
            vec![0.0, 0.25, 0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn uneven_length_places_impulses_in_their_time_bins() {
        let mut signal = [0.0; 289];
        signal[2] = -0.25;
        signal[144] = -0.75;
        signal[288] = 1.0;
        let peaks = waveform_peaks(&signal);
        assert_eq!(peaks.len(), 96);
        assert_eq!((peaks[0], peaks[48], peaks[95]), (0.25, 0.75, 1.0));
        assert_eq!(peaks.iter().filter(|&&peak| peak > 0.0).count(), 3);
    }
}
