//! Small dependency-free 3D math layer with explicit column-major matrix semantics.

use std::fmt;
use std::ops::{Add, Mul, Sub};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vector3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}
impl Vector3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    pub const X: Self = Self {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };
    pub const Y: Self = Self {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };
    pub const Z: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };
    #[must_use]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }
    #[must_use]
    pub fn cross(self, rhs: Self) -> Self {
        Self {
            x: self.y * rhs.z - self.z * rhs.y,
            y: self.z * rhs.x - self.x * rhs.z,
            z: self.x * rhs.y - self.y * rhs.x,
        }
    }
    #[must_use]
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }
    #[must_use]
    pub fn length(self) -> f32 {
        self.length_squared().sqrt()
    }
    pub fn normalized(self) -> Result<Self, MathError> {
        let length = self.length();
        if !length.is_finite() || length <= f32::EPSILON {
            return Err(MathError::DegenerateVector);
        }
        Ok(self * (1.0 / length))
    }
    #[must_use]
    pub fn lerp(self, rhs: Self, t: f32) -> Self {
        self * (1.0 - t) + rhs * t
    }
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
}
impl Add for Vector3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
            z: self.z + rhs.z,
        }
    }
}
impl Sub for Vector3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
        }
    }
}
impl Mul<f32> for Vector3 {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self {
            x: self.x * rhs,
            y: self.y * rhs,
            z: self.z * rhs,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quaternion {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}
impl Default for Quaternion {
    fn default() -> Self {
        Self::IDENTITY
    }
}
impl Quaternion {
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };
    pub fn from_axis_angle(axis: Vector3, angle: f32) -> Result<Self, MathError> {
        if !angle.is_finite() {
            return Err(MathError::NonFinite);
        }
        let axis = axis.normalized()?;
        let half = angle * 0.5;
        let (sin, cos) = half.sin_cos();
        Ok(Self {
            x: axis.x * sin,
            y: axis.y * sin,
            z: axis.z * sin,
            w: cos,
        })
    }
    #[must_use]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w
    }
    pub fn normalized(self) -> Result<Self, MathError> {
        let length = self.dot(self).sqrt();
        if !length.is_finite() || length <= f32::EPSILON {
            return Err(MathError::DegenerateQuaternion);
        }
        Ok(Self {
            x: self.x / length,
            y: self.y / length,
            z: self.z / length,
            w: self.w / length,
        })
    }
    pub fn slerp(self, other: Self, t: f32) -> Result<Self, MathError> {
        if !t.is_finite() {
            return Err(MathError::NonFinite);
        }
        let a = self.normalized()?;
        let mut b = other.normalized()?;
        let mut cosine = a.dot(b);
        if cosine < 0.0 {
            b = Self {
                x: -b.x,
                y: -b.y,
                z: -b.z,
                w: -b.w,
            };
            cosine = -cosine;
        }
        if cosine > 0.9995 {
            return Self {
                x: a.x + (b.x - a.x) * t,
                y: a.y + (b.y - a.y) * t,
                z: a.z + (b.z - a.z) * t,
                w: a.w + (b.w - a.w) * t,
            }
            .normalized();
        }
        let theta = cosine.clamp(-1.0, 1.0).acos();
        let denominator = theta.sin();
        let a_weight = ((1.0 - t) * theta).sin() / denominator;
        let b_weight = (t * theta).sin() / denominator;
        Self {
            x: a.x * a_weight + b.x * b_weight,
            y: a.y * a_weight + b.y * b_weight,
            z: a.z * a_weight + b.z * b_weight,
            w: a.w * a_weight + b.w * b_weight,
        }
        .normalized()
    }
    #[must_use]
    pub fn rotate(self, vector: Vector3) -> Vector3 {
        let qv = Vector3 {
            x: self.x,
            y: self.y,
            z: self.z,
        };
        let t = qv.cross(vector) * 2.0;
        vector + t * self.w + qv.cross(t)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matrix4(pub [f32; 16]);
impl Default for Matrix4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}
impl Matrix4 {
    pub const IDENTITY: Self = Self([
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]);
    #[must_use]
    pub fn translation(v: Vector3) -> Self {
        let mut m = Self::IDENTITY;
        m.0[12] = v.x;
        m.0[13] = v.y;
        m.0[14] = v.z;
        m
    }
    #[must_use]
    pub fn scale(v: Vector3) -> Self {
        let mut m = Self::IDENTITY;
        m.0[0] = v.x;
        m.0[5] = v.y;
        m.0[10] = v.z;
        m
    }
    pub fn from_quaternion(q: Quaternion) -> Result<Self, MathError> {
        let q = q.normalized()?;
        let (x2, y2, z2) = (q.x + q.x, q.y + q.y, q.z + q.z);
        let (xx, xy, xz) = (q.x * x2, q.x * y2, q.x * z2);
        let (yy, yz, zz) = (q.y * y2, q.y * z2, q.z * z2);
        let (wx, wy, wz) = (q.w * x2, q.w * y2, q.w * z2);
        Ok(Self([
            1.0 - (yy + zz),
            xy + wz,
            xz - wy,
            0.0,
            xy - wz,
            1.0 - (xx + zz),
            yz + wx,
            0.0,
            xz + wy,
            yz - wx,
            1.0 - (xx + yy),
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ]))
    }
    #[must_use]
    pub fn transform_point(self, p: Vector3) -> Vector3 {
        let x = self.0[0] * p.x + self.0[4] * p.y + self.0[8] * p.z + self.0[12];
        let y = self.0[1] * p.x + self.0[5] * p.y + self.0[9] * p.z + self.0[13];
        let z = self.0[2] * p.x + self.0[6] * p.y + self.0[10] * p.z + self.0[14];
        let w = self.0[3] * p.x + self.0[7] * p.y + self.0[11] * p.z + self.0[15];
        if w != 0.0 && w != 1.0 {
            Vector3 {
                x: x / w,
                y: y / w,
                z: z / w,
            }
        } else {
            Vector3 { x, y, z }
        }
    }
}
impl Mul for Matrix4 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let mut result = [0.0; 16];
        for col in 0..4 {
            for row in 0..4 {
                result[col * 4 + row] = self.0[row] * rhs.0[col * 4]
                    + self.0[4 + row] * rhs.0[col * 4 + 1]
                    + self.0[8 + row] * rhs.0[col * 4 + 2]
                    + self.0[12 + row] * rhs.0[col * 4 + 3];
            }
        }
        Self(result)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MathError {
    DegenerateVector,
    DegenerateQuaternion,
    NonFinite,
}
impl fmt::Display for MathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "math error: {self:?}")
    }
}
impl std::error::Error for MathError {}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vector_and_rotation_operations_are_stable() {
        assert_eq!(Vector3::X.cross(Vector3::Y), Vector3::Z);
        let rotation =
            Quaternion::from_axis_angle(Vector3::Z, std::f32::consts::FRAC_PI_2).unwrap();
        let rotated = rotation.rotate(Vector3::X);
        assert!(rotated.x.abs() < 1e-5 && (rotated.y - 1.0).abs() < 1e-5);
    }
    #[test]
    fn column_major_matrix_composition_transforms_point() {
        let matrix = Matrix4::translation(Vector3 {
            x: 2.0,
            y: 3.0,
            z: 4.0,
        }) * Matrix4::scale(Vector3 {
            x: 2.0,
            y: 2.0,
            z: 2.0,
        });
        assert_eq!(
            matrix.transform_point(Vector3::X),
            Vector3 {
                x: 4.0,
                y: 3.0,
                z: 4.0
            }
        );
    }
}
