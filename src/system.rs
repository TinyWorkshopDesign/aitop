//! Letture di macOS senza sudo: processi, tempo GPU per processo, limite Metal.

use core_foundation::array::CFArray;
use core_foundation::base::{CFType, CFTypeRef, TCFType};
use core_foundation::dictionary::CFDictionary;
use core_foundation::number::CFNumber;
use core_foundation::string::{CFString, CFStringRef};
use std::collections::HashMap;
use std::ffi::{CString, c_char, c_int, c_void};
use std::path::PathBuf;

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOServiceMatching(name: *const c_char) -> *mut c_void;
    fn IOServiceGetMatchingServices(port: u32, matching: *mut c_void, iter: *mut u32) -> c_int;
    fn IOIteratorNext(iter: u32) -> u32;
    fn IOObjectRelease(obj: u32) -> c_int;
    fn IORegistryEntryGetChildIterator(entry: u32, plane: *const c_char, iter: *mut u32) -> c_int;
    fn IORegistryEntryCreateCFProperty(entry: u32, key: CFStringRef, alloc: *const c_void, opts: u32) -> CFTypeRef;
}

unsafe extern "C" {
    fn proc_pidfdinfo(pid: c_int, fd: c_int, flavor: c_int, buf: *mut c_void, size: c_int) -> c_int;
}

fn property(entry: u32, key: &str) -> Option<CFType> {
    let key = CFString::new(key);
    let v = unsafe { IORegistryEntryCreateCFProperty(entry, key.as_concrete_TypeRef(), std::ptr::null(), 0) };
    (!v.is_null()).then(|| unsafe { CFType::wrap_under_create_rule(v) })
}

fn for_each(iter: u32, mut f: impl FnMut(u32)) {
    loop {
        let obj = unsafe { IOIteratorNext(iter) };
        if obj == 0 {
            break;
        }
        f(obj);
        unsafe { IOObjectRelease(obj) };
    }
    unsafe { IOObjectRelease(iter) };
}

/// Somma di accumulatedGPUTime (ns) di un client dell'acceleratore.
fn client_gpu_ns(client: u32) -> u64 {
    let Some(usage) = property(client, "AppUsage").and_then(|p| p.downcast_into::<CFArray>()) else {
        return 0;
    };
    let key = CFString::from_static_string("accumulatedGPUTime");
    usage
        .iter()
        .filter_map(|item| {
            let item = unsafe { CFType::wrap_under_get_rule(*item) };
            let dict = item.downcast_into::<CFDictionary>()?;
            let value = dict.find(key.as_CFTypeRef())?;
            unsafe { CFType::wrap_under_get_rule(*value) }.downcast_into::<CFNumber>()?.to_i64()
        })
        .map(|ns| ns.max(0) as u64)
        .sum()
}

/// pid -> tempo GPU accumulato in ns, dai client aperti sull'acceleratore.
pub fn gpu_time_by_pid() -> HashMap<i32, u64> {
    let mut out = HashMap::new();
    let mut services = 0;
    let matching = unsafe { IOServiceMatching(c"IOAccelerator".as_ptr()) };
    if unsafe { IOServiceGetMatchingServices(0, matching, &mut services) } != 0 {
        return out;
    }
    for_each(services, |acc| {
        let mut children = 0;
        if unsafe { IORegistryEntryGetChildIterator(acc, c"IOService".as_ptr(), &mut children) } != 0 {
            return;
        }
        for_each(children, |client| {
            // "pid 52525, ds4-server"
            let pid = property(client, "IOUserClientCreator")
                .and_then(|p| p.downcast_into::<CFString>())
                .and_then(|s| s.to_string().strip_prefix("pid ")?.split(',').next()?.parse().ok());
            if let Some(pid) = pid {
                *out.entry(pid).or_default() += client_gpu_ns(client);
            }
        });
    });
    out
}

#[derive(Clone, Copy, Default)]
pub struct Usage {
    pub cpu_ns: u64,
    pub footprint: u64,
}

/// None per i processi di altri utenti (es. WindowServer).
#[allow(deprecated)] // libc rimanda a mach2 per mach_timebase_info: non vale una dipendenza in più
pub fn usage(pid: i32) -> Option<Usage> {
    static TICK: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let tick = *TICK.get_or_init(|| {
        let mut tb = libc::mach_timebase_info { numer: 0, denom: 0 };
        unsafe { libc::mach_timebase_info(&mut tb) };
        if tb.denom == 0 { 1.0 } else { f64::from(tb.numer) / f64::from(tb.denom) }
    });
    let mut ri: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    let ok = unsafe { libc::proc_pid_rusage(pid, libc::RUSAGE_INFO_V4, &mut ri as *mut _ as *mut _) };
    (ok == 0).then(|| Usage {
        cpu_ns: ((ri.ri_user_time + ri.ri_system_time) as f64 * tick) as u64,
        footprint: ri.ri_phys_footprint,
    })
}

pub fn pids() -> Vec<i32> {
    let n = unsafe { libc::proc_listallpids(std::ptr::null_mut(), 0) }.max(0) as usize;
    let mut v = vec![0i32; n + 64];
    let bytes = (v.len() * size_of::<i32>()) as c_int;
    let got = unsafe { libc::proc_listallpids(v.as_mut_ptr().cast(), bytes) }.max(0) as usize;
    v.truncate(got);
    v.retain(|&p| p > 0);
    v
}

pub fn exe_path(pid: i32) -> Option<String> {
    let mut buf = [0u8; 4096];
    let n = unsafe { libc::proc_pidpath(pid, buf.as_mut_ptr().cast(), buf.len() as u32) };
    (n > 0).then(|| String::from_utf8_lossy(&buf[..n as usize]).into_owned())
}

pub fn argv(pid: i32) -> Option<Vec<String>> {
    let mut mib = [libc::CTL_KERN, libc::KERN_PROCARGS2, pid];
    let mut size = 0usize;
    let null = std::ptr::null_mut();
    if unsafe { libc::sysctl(mib.as_mut_ptr(), 3, null, &mut size, null, 0) } != 0 {
        return None;
    }
    let mut buf = vec![0u8; size];
    if unsafe { libc::sysctl(mib.as_mut_ptr(), 3, buf.as_mut_ptr().cast(), &mut size, null, 0) } != 0 {
        return None;
    }
    buf.truncate(size);
    let argc = i32::from_ne_bytes(buf.get(..4)?.try_into().ok()?).max(0) as usize;
    let rest = &buf[4..];
    // percorso dell'eseguibile, riempimento di NUL, poi argc stringhe
    let path_end = rest.iter().position(|&b| b == 0)?;
    let start = path_end + rest[path_end..].iter().position(|&b| b != 0)?;
    Some(rest[start..].split(|&b| b == 0).take(argc).map(|a| String::from_utf8_lossy(a).into_owned()).collect())
}

/// File regolare a cui punta un descrittore del processo (es. stdout rediretto sul log).
pub fn fd_file(pid: i32, fd: i32) -> Option<PathBuf> {
    const PROC_PIDFDVNODEPATHINFO: c_int = 2;
    // struct vnode_fdinfowithpath: proc_fileinfo (24) + vnode_info (152) + path[1024]
    const PATH_AT: usize = 176;
    let mut buf = [0u8; PATH_AT + 1024];
    let n = unsafe { proc_pidfdinfo(pid, fd, PROC_PIDFDVNODEPATHINFO, buf.as_mut_ptr().cast(), buf.len() as c_int) };
    if n as usize != buf.len() {
        return None;
    }
    let path = &buf[PATH_AT..];
    let path = PathBuf::from(String::from_utf8_lossy(&path[..path.iter().position(|&b| b == 0)?]).into_owned());
    path.is_file().then_some(path)
}

pub fn sysctl_u32(name: &str) -> Option<u32> {
    let name = CString::new(name).ok()?;
    let mut v = 0u32;
    let mut size = size_of::<u32>();
    let ok = unsafe { libc::sysctlbyname(name.as_ptr(), &mut v as *mut _ as *mut _, &mut size, std::ptr::null_mut(), 0) };
    (ok == 0).then_some(v)
}

pub fn now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)
}
