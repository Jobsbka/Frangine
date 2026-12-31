//! Allocation-free digital signal processing primitives.

use std::f64::consts::PI;
use std::fmt;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Biquad filter response type.
pub enum BiquadType {
    /// Second-order low-pass filter.
    LowPass,
    /// Second-order high-pass filter.
    HighPass,
    /// Band-pass filter.
    BandPass,
    /// Band-stop (notch) filter.
    Notch,
    /// Peaking equalizer filter.
    Peak,
    /// Low-shelf equalizer filter.
    LowShelf,
    /// High-shelf equalizer filter.
    HighShelf,
}

#[derive(Clone, Copy, Debug, PartialEq)]
/// Errors produced by biquad filter configuration.
pub enum DspError {
    /// Sample rate is zero or non-finite.
    InvalidSampleRate,
    /// Cutoff frequency is non-positive or above Nyquist.
    InvalidFrequency,
    /// Quality factor Q is non-positive.
    InvalidQ,
    /// A filter parameter is NaN or infinite.
    NonFiniteParameter,
    /// Filter coefficients are non-finite or yield a zero denominator.
    InvalidCoefficients,
}

impl fmt::Display for DspError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSampleRate => {
                f.write_str("некорректная конфигурация биквад-фильтра: частота дискретизации")
            }
            Self::InvalidFrequency => {
                f.write_str("некорректная конфигурация биквад-фильтра: частота среза")
            }
            Self::InvalidQ => {
                f.write_str("некорректная конфигурация биквад-фильтра: добротность Q")
            }
            Self::NonFiniteParameter => {
                f.write_str("некорректная конфигурация биквад-фильтра: не конечный параметр")
            }
            Self::InvalidCoefficients => {
                f.write_str("некорректная конфигурация биквад-фильтра: коэффициенты")
            }
        }
    }
}
impl std::error::Error for DspError {}

/// Direct Form I biquad. Per-sample and in-place block processing allocate no memory.
#[derive(Clone, Debug)]
pub struct BiquadFilter {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl Default for BiquadFilter {
    fn default() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }
}

impl BiquadFilter {
    /// Configure filter type, frequency in hertz, Q, gain in dB, and sample rate in hertz.
    pub fn set_parameters(
        &mut self,
        kind: BiquadType,
        frequency: f64,
        q: f64,
        gain_db: f64,
        sample_rate: f64,
    ) -> Result<(), DspError> {
        if !frequency.is_finite()
            || !q.is_finite()
            || !gain_db.is_finite()
            || !sample_rate.is_finite()
        {
            return Err(DspError::NonFiniteParameter);
        }
        if sample_rate <= 0.0 {
            return Err(DspError::InvalidSampleRate);
        }
        if frequency <= 0.0 || frequency >= sample_rate * 0.5 {
            return Err(DspError::InvalidFrequency);
        }
        if q <= 0.0 {
            return Err(DspError::InvalidQ);
        }

        let omega = 2.0 * PI * frequency / sample_rate;
        let (sin, cos) = omega.sin_cos();
        let alpha = sin / (2.0 * q);
        let a_gain = 10.0_f64.powf(gain_db / 40.0);
        let (b0, b1, b2, a0, a1, a2) = match kind {
            BiquadType::LowPass => (
                (1.0 - cos) * 0.5,
                1.0 - cos,
                (1.0 - cos) * 0.5,
                1.0 + alpha,
                -2.0 * cos,
                1.0 - alpha,
            ),
            BiquadType::HighPass => (
                (1.0 + cos) * 0.5,
                -(1.0 + cos),
                (1.0 + cos) * 0.5,
                1.0 + alpha,
                -2.0 * cos,
                1.0 - alpha,
            ),
            BiquadType::BandPass => (alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * cos, 1.0 - alpha),
            BiquadType::Notch => (1.0, -2.0 * cos, 1.0, 1.0 + alpha, -2.0 * cos, 1.0 - alpha),
            BiquadType::Peak => (
                1.0 + alpha * a_gain,
                -2.0 * cos,
                1.0 - alpha * a_gain,
                1.0 + alpha / a_gain,
                -2.0 * cos,
                1.0 - alpha / a_gain,
            ),
            BiquadType::LowShelf => {
                let beta = a_gain.sqrt() * alpha;
                (
                    a_gain * ((a_gain + 1.0) - (a_gain - 1.0) * cos + beta),
                    2.0 * a_gain * ((a_gain - 1.0) - (a_gain + 1.0) * cos),
                    a_gain * ((a_gain + 1.0) - (a_gain - 1.0) * cos - beta),
                    (a_gain + 1.0) + (a_gain - 1.0) * cos + beta,
                    -2.0 * ((a_gain - 1.0) + (a_gain + 1.0) * cos),
                    (a_gain + 1.0) + (a_gain - 1.0) * cos - beta,
                )
            }
            BiquadType::HighShelf => {
                let beta = a_gain.sqrt() * alpha;
                (
                    a_gain * ((a_gain + 1.0) + (a_gain - 1.0) * cos + beta),
                    -2.0 * a_gain * ((a_gain - 1.0) + (a_gain + 1.0) * cos),
                    a_gain * ((a_gain + 1.0) + (a_gain - 1.0) * cos - beta),
                    (a_gain + 1.0) - (a_gain - 1.0) * cos + beta,
                    2.0 * ((a_gain - 1.0) - (a_gain + 1.0) * cos),
                    (a_gain + 1.0) - (a_gain - 1.0) * cos - beta,
                )
            }
        };
        if !a0.is_finite() || a0.abs() <= f64::EPSILON {
            return Err(DspError::InvalidCoefficients);
        }
        self.set_coefficients(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)?;
        Ok(())
    }

    /// Set normalized biquad coefficients directly after validation.
    pub fn set_coefficients(
        &mut self,
        b0: f64,
        b1: f64,
        b2: f64,
        a1: f64,
        a2: f64,
    ) -> Result<(), DspError> {
        if ![b0, b1, b2, a1, a2].iter().all(|v| v.is_finite()) {
            return Err(DspError::InvalidCoefficients);
        }
        self.b0 = b0;
        self.b1 = b1;
        self.b2 = b2;
        self.a1 = a1;
        self.a2 = a2;
        Ok(())
    }

    #[must_use]
    /// Process one sample through the direct-form biquad filter.
    pub fn process(&mut self, input: f32) -> f32 {
        let output = self.b0 * f64::from(input) + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = f64::from(input);
        self.y2 = self.y1;
        self.y1 = output;
        output as f32
    }

    /// Process an in-place block of samples without allocating.
    pub fn process_block(&mut self, samples: &mut [f32]) {
        for sample in samples {
            *sample = self.process(*sample);
        }
    }

    /// Clear delay-line state.
    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dsp_error_display_is_russian() {
        let text = DspError::InvalidQ.to_string();
        assert!(text.contains("биквад"));
        assert!(text
            .chars()
            .any(|ch| ('\u{0400}'..='\u{04FF}').contains(&ch)));
    }

    #[test]
    fn default_is_unity_and_reset_clears_state() {
        let mut filter = BiquadFilter::default();
        assert_eq!(filter.process(0.25), 0.25);
        filter.reset();
        assert_eq!(filter.process(0.0), 0.0);
    }
    #[test]
    fn lowpass_is_finite_and_rejects_invalid_parameters() {
        let mut filter = BiquadFilter::default();
        filter
            .set_parameters(BiquadType::LowPass, 1000.0, 0.707, 0.0, 48000.0)
            .unwrap();
        let mut samples = [1.0; 128];
        filter.process_block(&mut samples);
        assert!(samples.iter().all(|sample| sample.is_finite()));
        assert!(matches!(
            filter.set_parameters(BiquadType::LowPass, 24000.0, 1.0, 0.0, 48000.0),
            Err(DspError::InvalidFrequency)
        ));
    }
}
