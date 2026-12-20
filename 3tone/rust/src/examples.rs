//! Deterministic, renderer-independent Doodle Jump gameplay model.

use crate::game::Vec2;
use std::fmt;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlatformKind {
    Normal,
    OneTime,
    HighJump,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Platform {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub kind: PlatformKind,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Player {
    pub position: Vec2,
    pub velocity: Vec2,
    pub width: f32,
    pub height: f32,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Controls {
    pub left: bool,
    pub right: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GameState {
    Ready,
    Playing,
    GameOver,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GameError {
    InvalidDimensions,
    InvalidDelta,
}
impl fmt::Display for GameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Doodle Jump error: {self:?}")
    }
}
impl std::error::Error for GameError {}

#[derive(Clone, Debug)]
pub struct DoodleJump {
    width: f32,
    height: f32,
    player: Player,
    platforms: Vec<Platform>,
    camera_y: f32,
    previous_player_y: f32,
    maximum_height: f32,
    score: u32,
    state: GameState,
    rng: u64,
}
impl DoodleJump {
    pub fn new(width: f32, height: f32, seed: u64) -> Result<Self, GameError> {
        if !width.is_finite() || !height.is_finite() || width < 180.0 || height < 200.0 {
            return Err(GameError::InvalidDimensions);
        }
        let mut game = Self {
            width,
            height,
            player: Player {
                position: Vec2 {
                    x: width / 2.0,
                    y: 100.0,
                },
                velocity: Vec2::default(),
                width: 30.0,
                height: 30.0,
            },
            platforms: Vec::new(),
            camera_y: 0.0,
            previous_player_y: 100.0,
            maximum_height: 100.0,
            score: 0,
            state: GameState::Ready,
            rng: if seed == 0 {
                0xa076_1d64_78bd_642f
            } else {
                seed
            },
        };
        game.generate_initial_platforms();
        Ok(game)
    }
    pub fn start(&mut self) {
        self.reset();
        self.state = GameState::Playing;
    }
    pub fn reset(&mut self) {
        self.player = Player {
            position: Vec2 {
                x: self.width / 2.0,
                y: 100.0,
            },
            velocity: Vec2::default(),
            width: 30.0,
            height: 30.0,
        };
        self.platforms.clear();
        self.camera_y = 0.0;
        self.previous_player_y = self.player.position.y;
        self.maximum_height = self.player.position.y;
        self.score = 0;
        self.state = GameState::Ready;
        self.generate_initial_platforms();
    }
    #[must_use]
    pub fn player(&self) -> Player {
        self.player
    }
    #[must_use]
    pub fn platforms(&self) -> &[Platform] {
        &self.platforms
    }
    #[must_use]
    pub fn camera_y(&self) -> f32 {
        self.camera_y
    }
    #[must_use]
    pub fn score(&self) -> u32 {
        self.score
    }
    #[must_use]
    pub fn record_height(&self) -> f32 {
        self.maximum_height
    }
    #[must_use]
    pub fn state(&self) -> GameState {
        self.state
    }

    pub fn update(&mut self, dt: f32, controls: Controls) -> Result<(), GameError> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(GameError::InvalidDelta);
        }
        if self.state != GameState::Playing {
            return Ok(());
        }
        let dt = dt.min(0.25);
        self.previous_player_y = self.player.position.y;
        self.player.velocity.y -= 800.0 * dt;
        self.player.velocity.x = if controls.left {
            -400.0
        } else if controls.right {
            400.0
        } else {
            0.0
        };
        self.player.position.x = (self.player.position.x + self.player.velocity.x * dt)
            .clamp(0.0, self.width - self.player.width);
        self.player.position.y += self.player.velocity.y * dt;
        self.collide_and_bounce();
        let center = self.camera_y + self.height / 2.0;
        if self.player.position.y > center {
            self.camera_y = self.player.position.y - self.height / 2.0;
        }
        self.prune_and_spawn();
        self.maximum_height = self.maximum_height.max(self.player.position.y);
        if self.player.position.y < self.camera_y - 50.0 {
            self.state = GameState::GameOver;
        }
        Ok(())
    }

    fn collide_and_bounce(&mut self) {
        if self.player.velocity.y > 0.0 {
            return;
        }
        let px = self.player.position.x;
        let py = self.player.position.y;
        if let Some(index) = self.platforms.iter().position(|p| {
            px + self.player.width > p.x
                && px < p.x + p.width
                && py + self.player.height > p.y
                && py < p.y + p.height
                && self.previous_player_y >= p.y + p.height
        }) {
            let platform = self.platforms[index];
            self.player.velocity.y = if platform.kind == PlatformKind::HighJump {
                1000.0
            } else {
                700.0
            };
            self.player.position.y = platform.y + platform.height;
            self.score = self.score.saturating_add(10);
            if platform.kind == PlatformKind::OneTime {
                self.platforms.remove(index);
            }
        }
    }

    fn generate_initial_platforms(&mut self) {
        let y = 50.0;
        self.platforms.push(Platform {
            x: self.player.position.x - 40.0,
            y,
            width: 80.0,
            height: 15.0,
            kind: PlatformKind::Normal,
        });
        let mut y_pos = y + 150.0;
        for _ in 0..10 {
            let kind = self.random_kind();
            let x = self.find_x(y_pos);
            self.platforms.push(Platform {
                x,
                y: y_pos,
                width: 80.0,
                height: 15.0,
                kind,
            });
            y_pos += 150.0 + self.random_unit() * 70.0;
        }
    }

    fn prune_and_spawn(&mut self) {
        self.platforms
            .retain(|p| p.y + p.height >= self.camera_y - 100.0);
        let mut highest = self
            .platforms
            .iter()
            .map(|p| p.y)
            .fold(self.camera_y + self.height + 100.0, f32::max)
            + 150.0;
        while self.platforms.len() < 15 {
            let kind = self.random_kind();
            let x = self.find_x(highest);
            self.platforms.push(Platform {
                x,
                y: highest,
                width: 80.0,
                height: 15.0,
                kind,
            });
            highest += 150.0 + self.random_unit() * 70.0;
        }
    }

    fn find_x(&mut self, y: f32) -> f32 {
        let min = 50.0_f32.min(self.width - 130.0);
        let max = (self.width - 130.0).max(min);
        let mut x = min + self.random_unit() * (max - min);
        for _ in 0..30 {
            let close = self
                .platforms
                .iter()
                .any(|p| (x - p.x).abs() < 100.0 && (y - p.y).abs() < 150.0);
            if !close {
                break;
            }
            x = min + self.random_unit() * (max - min);
        }
        x
    }
    fn random_kind(&mut self) -> PlatformKind {
        match self.random_range(10) {
            0..=6 => PlatformKind::Normal,
            7 => PlatformKind::OneTime,
            _ => PlatformKind::HighJump,
        }
    }
    fn random_range(&mut self, upper: u32) -> u32 {
        (self.next_random() % u64::from(upper)) as u32
    }
    fn random_unit(&mut self) -> f32 {
        (self.next_random() >> 40) as f32 / ((1_u32 << 24) - 1) as f32
    }
    fn next_random(&mut self) -> u64 {
        self.rng = self.rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn seeded_worlds_are_deterministic_and_controls_move_player() {
        let mut a = DoodleJump::new(600.0, 800.0, 123).unwrap();
        let mut b = DoodleJump::new(600.0, 800.0, 123).unwrap();
        assert_eq!(a.platforms(), b.platforms());
        a.start();
        b.start();
        a.update(
            0.1,
            Controls {
                left: true,
                right: false,
            },
        )
        .unwrap();
        b.update(
            0.1,
            Controls {
                left: true,
                right: false,
            },
        )
        .unwrap();
        assert_eq!(a.player(), b.player());
        assert!(a.player().position.x < 300.0);
    }
    #[test]
    fn rejects_invalid_frame_time_and_small_worlds() {
        assert_eq!(
            DoodleJump::new(100.0, 100.0, 0).err(),
            Some(GameError::InvalidDimensions)
        );
        let mut game = DoodleJump::new(600.0, 800.0, 1).unwrap();
        assert_eq!(
            game.update(f32::NAN, Controls::default()),
            Err(GameError::InvalidDelta)
        );
    }
}
