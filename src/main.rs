use winit::event_loop::EventLoop;

mod app;
mod engine;
mod font_engine;
mod physics;
mod protocol;
mod random;

use crate::app::*;

fn main() {
    let event_loop = EventLoop::new().unwrap();
    let mut app = App::new(&event_loop);
    event_loop.run_app(&mut app).unwrap();
}
