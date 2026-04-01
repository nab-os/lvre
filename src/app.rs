use std::sync::Arc;

use glam::{Mat4, Vec2, Vec3};
use vulkano::swapchain::Surface;
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{self, ActiveEventLoop, EventLoop},
    window::{Window, WindowId},
};

use crate::engine::Engine;

pub struct App {
    engine: Engine,
    last_mouse_pos: Vec2,
    mouse_pos: Vec2,
}

impl App {
    pub fn new(event_loop: &EventLoop<()>) -> Self {
        let engine = Engine::new(&event_loop);
        App {
            engine,
            last_mouse_pos: Vec2 { x: 0.0, y: 0.0 },
            mouse_pos: Vec2 { x: 0.0, y: 0.0 },
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let window = Arc::new(
            event_loop
                .create_window(Window::default_attributes())
                .unwrap(),
        );

        self.engine.attach_window(window);

        let cs = cs::load(self.engine.device.clone())
            .unwrap()
            .entry_point("main")
            .unwrap();
        let vs = vs::load(self.engine.device.clone())
            .unwrap()
            .entry_point("main")
            .unwrap();
        let fs = fs::load(self.engine.device.clone())
            .unwrap()
            .entry_point("main")
            .unwrap();

        self.engine.create_compute_pipeline(cs).unwrap();
        self.engine.create_graphics_pipeline(vs, fs).unwrap();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(_) => {
                if let Some(context) = self.engine.context.as_mut() {
                    context.recreate_swapchain = true;
                }
            }
            WindowEvent::CursorMoved {
                device_id: _,
                position,
            } => {
                self.mouse_pos = Vec2 {
                    x: position.x as f32,
                    y: position.y as f32,
                };
            }
            WindowEvent::MouseInput {
                device_id: _,
                state,
                button,
            } => {}
            WindowEvent::RedrawRequested => {
                let (mut builder, future, image_index) = self.engine.start_render_pass().unwrap();

                // builder
                //     .bind_pipeline_graphics(rcx.pipeline.clone())
                //     .unwrap()
                //     .bind_descriptor_sets(
                //         PipelineBindPoint::Graphics,
                //         rcx.pipeline.layout().clone(),
                //         0,
                //         descriptor_set.clone(),
                //     )
                //     .unwrap()
                //     .bind_vertex_buffers(0, rcx.vertex_buffer.clone())
                //     .unwrap()
                //     .push_constants(rcx.pipeline.layout().clone(), 0, push_constants)
                //     .unwrap();
                // unsafe { builder.draw(rcx.vertex_buffer.len() as u32, 1, 0, 0) }.unwrap();

                // rcx.text = rcx
                //     .font_engine
                //     .new_text(
                //         self.device.clone(),
                //         self.queue.clone(),
                //         generate_random_string(10_000),
                //     )
                //     .unwrap();
                // rcx.font_engine
                //     .render_text(&mut builder, projection_matrix, rcx.text.clone());

                self.engine.end_render_pass(builder, future, image_index);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        // let rcx = self.rcx.as_mut().unwrap();
        // rcx.window.request_redraw();
    }
}

pub fn make_projection(sim_size: Vec2, win_size: Vec2) -> Mat4 {
    let sim_aspect = sim_size.x / sim_size.y;
    let win_aspect = win_size.x / win_size.y;

    let (scale_x, scale_y) = if win_aspect > sim_aspect {
        (sim_aspect / win_aspect, 1.0)
    } else {
        (1.0, win_aspect / sim_aspect)
    };

    // Orthographic projection in simulation space
    let ortho = Mat4::orthographic_rh_gl(0.0, sim_size.x, sim_size.y, 0.0, -1.0, 1.0);
    let flip_y = Mat4::from_scale(Vec3::new(1.0, -1.0, 1.0));

    // Aspect correction scale
    let aspect_scale = Mat4::from_scale(Vec3::new(scale_x, scale_y, 1.0));

    // Final projection
    aspect_scale * flip_y * ortho
}

mod vs {
    vulkano_shaders::shader! {
        ty: "vertex",
        path: "src/vertex.glsl",
        include: ["."],
    }
}

mod fs {
    vulkano_shaders::shader! {
        ty: "fragment",
        path: "src/fragment.glsl",
        include: ["."],
    }
}

mod cs {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/physics.glsl",
        include: ["."],

    }
}

mod ts {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/trajectory.glsl",
        include: ["."],
    }
}

mod rs {
    vulkano_shaders::shader! {
        ty: "compute",
        path: "src/reduction.glsl",
        include: ["."],
        spirv_version: "1.3"
    }
}
