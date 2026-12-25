//! macOS readings without sudo: processes, per-process GPU time, Metal limit.

use core_foundation::array::CFArray;
use core_foundation::base::{CFType, CFTypeRef, TCFType};
use core_foundation::dictionary::CFDictionary;
use core_foundation::number::CFNumber;
use core_foundation::string::{CFString, CFStringRef};
use std::collections::HashMap;
use std::ffi::{CString, c_char, c_int, c_void};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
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

/// Sum of accumulatedGPUTime (ns) for one accelerator client.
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

/// pid -> accumulated GPU time in ns, from the clients open on the accelerator.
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

/// None for other users' processes (e.g. WindowServer).
#[allow(deprecated)] // libc points to mach2 for mach_timebase_info: not worth another dependency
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
    // executable path, NUL padding, then argc strings
    let path_end = rest.iter().position(|&b| b == 0)?;
    let start = path_end + rest[path_end..].iter().position(|&b| b != 0)?;
    Some(rest[start..].split(|&b| b == 0).take(argc).map(|a| String::from_utf8_lossy(a).into_owned()).collect())
}

/// Regular file a process descriptor points to (e.g. stdout redirected to the log).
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

/// Address on which the process accepts TCP connections, whatever its arguments say.
pub fn listening(pid: i32) -> Option<SocketAddr> {
    const PROC_PIDFDSOCKETINFO: c_int = 3;
    const PROX_FDTYPE_SOCKET: u32 = 2;
    const SOCKINFO_TCP: i32 = 2;
    const TSI_S_LISTEN: i32 = 1;
    // struct socket_fdinfo, from <sys/proc_info.h>
    const SIZE: usize = 792;
    const KIND: usize = 256;
    const LPORT: usize = 268;
    const VFLAG: usize = 288;
    const LADDR: usize = 312;
    const STATE: usize = 344;
    let mut fds = vec![0u32; 2 * 4096];
    let cap = (fds.len() * 4) as c_int;
    let n = unsafe { libc::proc_pidinfo(pid, libc::PROC_PIDLISTFDS, 0, fds.as_mut_ptr().cast(), cap) }.max(0);
    fds.truncate(n as usize / 4);
    let mut found: Vec<SocketAddr> = fds
        .chunks_exact(2)
        .filter(|fd| fd[1] == PROX_FDTYPE_SOCKET)
        .filter_map(|fd| {
            let mut b = [0u8; SIZE];
            let (ptr, len) = (b.as_mut_ptr().cast(), SIZE as c_int);
            if unsafe { proc_pidfdinfo(pid, fd[0] as c_int, PROC_PIDFDSOCKETINFO, ptr, len) } != len {
                return None;
            }
            let int = |at: usize| i32::from_ne_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
            if int(KIND) != SOCKINFO_TCP || int(STATE) != TSI_S_LISTEN {
                return None;
            }
            // Network byte order in the low half; IPv4 sits in the last 4 bytes of the address.
            let port = u16::from_be_bytes([b[LPORT], b[LPORT + 1]]);
            let v6: [u8; 16] = b[LADDR..LADDR + 16].try_into().ok()?;
            let ip: IpAddr = if b[VFLAG] & 1 != 0 {
                Ipv4Addr::new(v6[12], v6[13], v6[14], v6[15]).into()
            } else {
                Ipv6Addr::from(v6).into()
            };
            let ip = match ip {
                IpAddr::V4(a) if a.is_unspecified() => Ipv4Addr::LOCALHOST.into(),
                IpAddr::V6(a) if a.is_unspecified() => Ipv6Addr::LOCALHOST.into(),
                other => other,
            };
            Some(SocketAddr::new(ip, port))
        })
        .collect();
    found.sort_by_key(|a| (!a.ip().is_loopback(), a.port()));
    found.first().copied()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_a_listening_port() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        assert_eq!(listening(std::process::id() as i32), Some(l.local_addr().unwrap()));
    }
}
