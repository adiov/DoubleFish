//! Show the save time in Resolve's status without changing the host's time zone.

pub(crate) fn local(written_utc: &str) -> String {
    let Some(utc) = parse(written_utc) else {
        return written_utc.to_owned();
    };
    match to_local(&utc) {
        Some(time) => time.minutes(),
        None => format!("{} UTC", utc.minutes()),
    }
}

// Field order and widths match Win32 SYSTEMTIME.
#[repr(C)]
#[derive(Default)]
struct Date {
    year: u16,
    month: u16,
    weekday: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    milliseconds: u16,
}

impl Date {
    fn minutes(&self) -> String {
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}",
            self.year, self.month, self.day, self.hour, self.minute
        )
    }
}

fn parse(text: &str) -> Option<Date> {
    let pattern = b"####-##-##T##:##:##Z";
    if text.len() != pattern.len()
        || !text.bytes().zip(pattern).all(|(byte, &expected)| {
            if expected == b'#' {
                byte.is_ascii_digit()
            } else {
                byte == expected
            }
        })
    {
        return None;
    }
    let date = Date {
        year: text[..4].parse().ok()?,
        month: text[5..7].parse().ok()?,
        day: text[8..10].parse().ok()?,
        hour: text[11..13].parse().ok()?,
        minute: text[14..16].parse().ok()?,
        second: text[17..19].parse().ok()?,
        ..Date::default()
    };
    // Reject invalid dates before timegm can normalize them to another day.
    let year = date.year;
    let days = match date.month {
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        1..=12 => 31,
        _ => return None,
    };
    (year != 0 && (1..=days).contains(&date.day) && date.hour < 24 && date.minute < 60 && date.second < 60)
        .then_some(date)
}

#[cfg(windows)]
fn to_local(utc: &Date) -> Option<Date> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SystemTimeToTzSpecificLocalTimeEx(zone: *const std::ffi::c_void, utc: *const Date, local: *mut Date) -> i32;
    }
    let mut time = Date::default();
    // SAFETY: null selects the system zone. Both SYSTEMTIME buffers live through the call.
    let ok = unsafe { SystemTimeToTzSpecificLocalTimeEx(std::ptr::null(), utc, &mut time) };
    (ok != 0).then_some(time)
}

#[cfg(target_os = "macos")]
fn to_local(utc: &Date) -> Option<Date> {
    // Darwin's struct tm and 64-bit time_t.
    #[repr(C)]
    #[derive(Default)]
    struct Tm {
        second: i32,
        minute: i32,
        hour: i32,
        day: i32,
        month: i32,
        year: i32,
        weekday: i32,
        yearday: i32,
        daylight: i32,
        offset: i64,
        zone: *const std::ffi::c_char,
    }
    unsafe extern "C" {
        fn timegm(date: *mut Tm) -> i64;
        fn localtime_r(seconds: *const i64, result: *mut Tm) -> *mut Tm;
    }
    let mut tm = Tm {
        second: i32::from(utc.second),
        minute: i32::from(utc.minute),
        hour: i32::from(utc.hour),
        day: i32::from(utc.day),
        month: i32::from(utc.month) - 1,
        year: i32::from(utc.year) - 1900,
        ..Tm::default()
    };
    // SAFETY: the validated year range fits time_t. Both calls use caller-owned buffers.
    let seconds = unsafe { timegm(&mut tm) };
    if unsafe { localtime_r(&seconds, &mut tm) }.is_null() {
        return None;
    }
    Some(Date {
        year: (tm.year + 1900).try_into().ok()?,
        month: (tm.month + 1) as u16,
        day: tm.day as u16,
        hour: tm.hour as u16,
        minute: tm.minute as u16,
        ..Date::default()
    })
}

#[cfg(not(any(windows, target_os = "macos")))]
fn to_local(_: &Date) -> Option<Date> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_timestamps_are_left_alone() {
        for text in [
            "",
            "2026-07-14 01:02:03Z",
            "2026-07-14T01:02:03+01:00",
            "20é6-07-14T01:02:03Z",
            "2100-02-29T18:00:00Z",
            "2026-04-31T12:00:00Z",
            "2026-01-01T24:00:00Z",
        ] {
            assert_eq!(local(text), text);
        }
        assert_eq!(parse("2000-02-29T18:00:03Z").unwrap().minutes(), "2000-02-29 18:00");
    }

    #[test]
    fn save_time_has_minute_precision() {
        let text = local("2026-07-14T01:02:03Z");
        #[cfg(any(windows, target_os = "macos"))]
        {
            // Accept all system zones without changing the process-wide zone in a parallel test.
            assert!(text.starts_with("2026-07-13 ") || text.starts_with("2026-07-14 "));
            assert_eq!(text.len(), 16);
            assert_eq!(&text[13..14], ":");
        }
        #[cfg(not(any(windows, target_os = "macos")))]
        assert_eq!(text, "2026-07-14 01:02 UTC");
    }
}
