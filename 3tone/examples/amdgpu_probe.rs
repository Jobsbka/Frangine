use std::process::ExitCode;

use threetone::platform_hsa::{hsa_probe, HsaError};

fn main() -> ExitCode {
    println!("3Tone AMDGPU/HSA probe");
    println!("Платформа: {}", std::env::consts::OS);

    match hsa_probe() {
        Ok(devices) => {
            if devices.is_empty() {
                println!("HSA/AMDGPU: совместимые GPU-агенты не найдены.");
                return ExitCode::from(2);
            }
            println!("HSA/AMDGPU: найдено агентов: {}", devices.len());
            for (index, device) in devices.iter().enumerate() {
                print!("  [{}] имя={} тип={}", index, device.name, device.kind);
                match device.memory_bytes {
                    Some(bytes) => println!(" память={} байт", bytes),
                    None => println!(" память=неизвестно"),
                }
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            let code: u8 = match &error {
                HsaError::NotAvailable(_) => 2,
                HsaError::NoDevice(_) => 2,
                HsaError::Init(_) => 2,
                HsaError::InvalidValue(_) => 2,
                HsaError::Driver { .. } => 2,
                HsaError::Unsupported(_) => 2,
                HsaError::Limit(_) => 2,
            };
            println!("Статус: {}", error);
            println!("Итог: HSA/AMDGPU недоступен на этой машине/платформе (честный статус).");
            ExitCode::from(code)
        }
    }
}
