//! Elision 原生 macOS 桌面应用（tao + wry，即 Tauri 2 官方原生窗口与 WKWebView 内核）。
//!
//! 职责：
//!   1. 自动定位仓库根目录，拉起 Python AI 编排服务（其内部驱动 Rust CoreAudio 声卡引擎）；
//!   2. 等待本地 HTTP 服务就绪后，在原生 macOS 暗色窗口内渲染智能 DJ 台；
//!   3. 原生拦截 Finder 文件/文件夹拖放，零拷贝把真实磁盘路径送入 `window.__AUTODJ_NATIVE_DROP__`；
//!   4. 退出窗口时自动优雅清理后台子进程，绝不留孤儿进程。

use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use tao::dpi::LogicalSize;
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoop};
use tao::window::{Theme, WindowBuilder};
use wry::{DragDropEvent, WebViewBuilder};

fn find_project_root() -> PathBuf {
    if let Ok(env_root) = std::env::var("AUTODJ_ROOT") {
        let p = PathBuf::from(env_root);
        if p.join("autodj/live/server.py").exists() {
            return p;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors() {
            if anc.join("autodj/live/server.py").exists() {
                return anc.to_path_buf();
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors() {
            if anc.join("autodj/live/server.py").exists() {
                return anc.to_path_buf();
            }
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf()
}

fn pick_port(preferred: u16) -> u16 {
    for p in preferred..preferred + 20 {
        if TcpListener::bind(("127.0.0.1", p)).is_ok() {
            return p;
        }
    }
    0
}

fn wait_for_port(port: u16, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return true;
        }
        thread::sleep(Duration::from_millis(120));
    }
    false
}

struct BackendGuard {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
}

impl BackendGuard {
    fn shutdown(&mut self) {
        // 先关闭 stdin 管道，触发 Python 的 --exit-on-stdin-eof 立即停掉 Rust 音频引擎并退出
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            let deadline = Instant::now() + Duration::from_millis(500);
            while Instant::now() < deadline {
                if let Ok(Some(_)) = child.try_wait() {
                    return;
                }
                thread::sleep(Duration::from_millis(20));
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for BackendGuard {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn spawn_backend(root: &Path, port: u16) -> Result<BackendGuard, String> {
    let python = root.join(".venv/bin/python");
    if !python.exists() {
        return Err(format!("找不到虚拟环境 Python: {}", python.display()));
    }
    let mut child = Command::new(&python)
        .current_dir(root)
        .args([
            "-m",
            "autodj.live.server",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--exit-on-stdin-eof",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("启动 Elision 后台服务失败: {e}"))?;
    let stdin = child.stdin.take();
    Ok(BackendGuard {
        child: Some(child),
        stdin,
    })
}

fn main() {
    let root = find_project_root();
    let port = pick_port(8765);
    let url = format!("http://127.0.0.1:{port}");

    let mut guard = spawn_backend(&root, port).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });

    let _ = wait_for_port(port, Duration::from_secs(12));

    let event_loop = EventLoop::new();
    let window = WindowBuilder::new()
        .with_title("Elision · 智能 DJ 台")
        .with_theme(Some(Theme::Dark))
        .with_inner_size(LogicalSize::new(1320.0, 860.0))
        .with_min_inner_size(LogicalSize::new(920.0, 640.0))
        .build(&event_loop)
        .expect("Failed to create desktop window");

    let (tx, rx) = std::sync::mpsc::channel::<Vec<String>>();
    let webview = WebViewBuilder::new()
        .with_url(&url)
        .with_background_color((26, 28, 34, 255))
        .with_devtools(cfg!(debug_assertions))
        .with_drag_drop_handler(move |event| match event {
            DragDropEvent::Drop { paths, .. } => {
                let list: Vec<String> = paths
                    .into_iter()
                    .filter_map(|p| p.to_str().map(|s| s.to_string()))
                    .collect();
                if !list.is_empty() {
                    let _ = tx.send(list);
                }
                true
            }
            _ => false,
        })
        .build(&window)
        .expect("Failed to initialize native WKWebView");

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::WaitUntil(Instant::now() + Duration::from_millis(80));
        while let Ok(paths) = rx.try_recv() {
            if let Ok(json_paths) = serde_json::to_string(&paths) {
                let js = format!(
                    "window.__AUTODJ_NATIVE_DROP__ && window.__AUTODJ_NATIVE_DROP__({json_paths});"
                );
                let _ = webview.evaluate_script(&js);
            }
        }
        match event {
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                guard.shutdown();
                *control_flow = ControlFlow::Exit;
            }
            Event::LoopDestroyed => {
                guard.shutdown();
            }
            _ => {}
        }
    });
}
