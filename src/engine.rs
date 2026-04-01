use std::sync::Arc;

use vulkano::{
    Validated, VulkanError, VulkanLibrary,
    command_buffer::{
        AutoCommandBufferBuilder, CommandBufferUsage, PrimaryAutoCommandBuffer,
        RenderPassBeginInfo, allocator::StandardCommandBufferAllocator,
    },
    descriptor_set::allocator::StandardDescriptorSetAllocator,
    device::{
        Device, DeviceCreateInfo, DeviceExtensions, Queue, QueueCreateInfo, QueueFlags,
        physical::PhysicalDeviceType,
    },
    image::{Image, ImageUsage, view::ImageView},
    instance::{Instance, InstanceCreateFlags, InstanceCreateInfo},
    memory::allocator::StandardMemoryAllocator,
    pipeline::{
        ComputePipeline, DynamicState, GraphicsPipeline, PipelineLayout,
        PipelineShaderStageCreateInfo,
        compute::ComputePipelineCreateInfo,
        graphics::{
            GraphicsPipelineCreateInfo,
            color_blend::{AttachmentBlend, ColorBlendAttachmentState, ColorBlendState},
            input_assembly::{InputAssemblyState, PrimitiveTopology},
            multisample::MultisampleState,
            rasterization::RasterizationState,
            vertex_input::{Vertex, VertexDefinition},
            viewport::{Viewport, ViewportState},
        },
        layout::PipelineDescriptorSetLayoutCreateInfo,
    },
    render_pass::{Framebuffer, FramebufferCreateInfo, RenderPass, Subpass},
    shader::EntryPoint,
    swapchain::{
        Surface, Swapchain, SwapchainAcquireFuture, SwapchainCreateInfo, SwapchainPresentInfo,
        acquire_next_image,
    },
    sync::{self, GpuFuture},
};
use winit::{event_loop::EventLoop, window::Window};

use crate::font_engine::FontEngine;

#[derive(Clone, Debug)]
pub struct ComputePipelineContext {
    pub pipeline: Arc<ComputePipeline>,
    pub descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,
    pub compute_shader: EntryPoint,
}

#[derive(Clone, Debug)]
pub struct GraphicsPipelineContext {
    pub pipeline: Arc<GraphicsPipeline>,
    pub descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,
    pub vertex_shader: EntryPoint,
    pub fragment_shader: EntryPoint,
}

#[derive(Clone, Debug)]
pub enum PipelineContextType {
    COMPUTE,
    GRAPHICS,
}

pub struct Engine {
    pub instance: Arc<Instance>,
    pub device: Arc<Device>,
    pub queue: Arc<Queue>,
    pub memory_allocator: Arc<StandardMemoryAllocator>,
    pub command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    pub context: Option<EngineContext>,
}

pub struct EngineContext {
    pub window: Arc<Window>,
    pub swapchain: Arc<Swapchain>,
    pub render_pass: Arc<RenderPass>,
    pub framebuffers: Vec<Arc<Framebuffer>>,
    pub viewport: Viewport,
    pub font_engine: Arc<FontEngine>,
    pub recreate_swapchain: bool,
    pub previous_frame_end: Option<Box<dyn GpuFuture>>,
}

impl Engine {
    pub fn new(event_loop: &EventLoop<()>) -> Self {
        let library = VulkanLibrary::new().unwrap();

        let required_extensions = Surface::required_extensions(event_loop).unwrap();
        let instance = Instance::new(
            library,
            InstanceCreateInfo {
                flags: InstanceCreateFlags::ENUMERATE_PORTABILITY,
                enabled_extensions: required_extensions,
                ..Default::default()
            },
        )
        .unwrap();

        let device_extensions = DeviceExtensions {
            khr_storage_buffer_storage_class: true,
            khr_swapchain: true,
            ..DeviceExtensions::empty()
        };

        let (physical_device, queue_family_index) = instance
            .enumerate_physical_devices()
            .unwrap()
            .filter(|p| p.supported_extensions().contains(&device_extensions))
            .filter_map(|p| {
                p.queue_family_properties()
                    .iter()
                    .position(|q| {
                        q.queue_flags.intersects(QueueFlags::COMPUTE)
                            && q.queue_flags.intersects(QueueFlags::GRAPHICS)
                    })
                    .map(|i| (p, i as u32))
            })
            .min_by_key(|(p, _)| match p.properties().device_type {
                PhysicalDeviceType::DiscreteGpu => 0,
                PhysicalDeviceType::IntegratedGpu => 1,
                PhysicalDeviceType::VirtualGpu => 2,
                PhysicalDeviceType::Cpu => 3,
                PhysicalDeviceType::Other => 4,
                _ => 5,
            })
            .expect("no suitable physical device found");

        println!(
            "Using device: {} (type: {:?})",
            physical_device.properties().device_name,
            physical_device.properties().device_type,
        );

        let (device, mut queues) = Device::new(
            physical_device,
            DeviceCreateInfo {
                enabled_extensions: device_extensions,
                queue_create_infos: vec![QueueCreateInfo {
                    queue_family_index,
                    ..Default::default()
                }],

                ..Default::default()
            },
        )
        .unwrap();

        let queue = queues.next().unwrap();

        let memory_allocator = Arc::new(StandardMemoryAllocator::new_default(device.clone()));

        let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
            device.clone(),
            Default::default(),
        ));

        Engine {
            instance,
            device,
            queue,
            memory_allocator,
            command_buffer_allocator,
            context: None,
        }
    }

    pub fn attach_window(self: &mut Self, window: Arc<Window>) {
        let surface = Surface::from_window(self.instance.clone(), window.clone()).unwrap();
        let window_size = window.inner_size();

        let (swapchain, images) = {
            let surface_capabilities = self
                .device
                .physical_device()
                .surface_capabilities(&surface, Default::default())
                .unwrap();
            let (image_format, _) = self
                .device
                .physical_device()
                .surface_formats(&surface, Default::default())
                .unwrap()[0];

            Swapchain::new(
                self.device.clone(),
                surface,
                SwapchainCreateInfo {
                    min_image_count: surface_capabilities.min_image_count.max(2),
                    image_format,
                    image_extent: window.inner_size().into(),
                    image_usage: ImageUsage::COLOR_ATTACHMENT,
                    composite_alpha: surface_capabilities
                        .supported_composite_alpha
                        .into_iter()
                        .next()
                        .unwrap(),
                    ..Default::default()
                },
            )
            .unwrap()
        };

        let render_pass = vulkano::single_pass_renderpass!(
            self.device.clone(),
            attachments: {
                color: {
                    format: swapchain.image_format(),
                    samples: 1,
                    load_op: Clear,
                    store_op: Store,
                },
            },
            pass: {
                color: [color],
                depth_stencil: {},
            },
        )
        .unwrap();

        let framebuffers = window_size_dependent_setup(&images, &render_pass);

        let font_engine = Arc::new(FontEngine::new(self.device.clone(), render_pass.clone()));

        let viewport = Viewport {
            offset: [0.0, 0.0],
            extent: window_size.into(),
            depth_range: 0.0..=1.0,
        };

        let previous_frame_end = Some(sync::now(self.device.clone()).boxed());

        self.context = Some(EngineContext {
            window,
            swapchain,
            render_pass,
            framebuffers,
            viewport,
            font_engine,
            recreate_swapchain: false,
            previous_frame_end,
        })
    }

    /// Create a graphical pipeline
    pub fn create_graphics_pipeline<T>(
        self: &Self,
        vertex_shader: EntryPoint,
        fragment_shader: EntryPoint,
    ) -> Result<GraphicsPipelineContext, ()>
    where
        T: Vertex,
    {
        match &self.context {
            Some(context) => {
                let pipeline = {
                    let vertex_input_state = T::per_vertex().definition(&vertex_shader).unwrap();
                    let stages = [
                        PipelineShaderStageCreateInfo::new(vertex_shader.clone()),
                        PipelineShaderStageCreateInfo::new(fragment_shader.clone()),
                    ];
                    let layout = PipelineLayout::new(
                        self.device.clone(),
                        PipelineDescriptorSetLayoutCreateInfo::from_stages(&stages)
                            .into_pipeline_layout_create_info(self.device.clone())
                            .unwrap(),
                    )
                    .unwrap();
                    let subpass = Subpass::from(context.render_pass.clone(), 0).unwrap();

                    GraphicsPipeline::new(
                        self.device.clone(),
                        None,
                        GraphicsPipelineCreateInfo {
                            stages: stages.into_iter().collect(),
                            vertex_input_state: Some(vertex_input_state),
                            input_assembly_state: Some(InputAssemblyState {
                                topology: PrimitiveTopology::TriangleStrip,
                                ..Default::default()
                            }),
                            viewport_state: Some(ViewportState::default()),
                            rasterization_state: Some(RasterizationState::default()),
                            multisample_state: Some(MultisampleState::default()),
                            color_blend_state: Some(ColorBlendState::with_attachment_states(
                                subpass.num_color_attachments(),
                                ColorBlendAttachmentState {
                                    blend: Some(AttachmentBlend::alpha()),
                                    ..Default::default()
                                },
                            )),
                            dynamic_state: [DynamicState::Viewport].into_iter().collect(),
                            subpass: Some(subpass.into()),
                            ..GraphicsPipelineCreateInfo::layout(layout)
                        },
                    )
                    .unwrap()
                };

                let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
                    self.device.clone(),
                    Default::default(),
                ));

                Ok(GraphicsPipelineContext {
                    pipeline,
                    descriptor_set_allocator,
                    vertex_shader,
                    fragment_shader,
                })
            }
            None => todo!(),
        }
    }

    /// Create a compute pipeline
    pub fn create_compute_pipeline(
        self: &Self,
        compute_shader: EntryPoint,
    ) -> Result<ComputePipelineContext, ()> {
        match &self.context {
            Some(_) => {
                let pipeline = {
                    let stage = PipelineShaderStageCreateInfo::new(compute_shader.clone());
                    let layout = PipelineLayout::new(
                        self.device.clone(),
                        PipelineDescriptorSetLayoutCreateInfo::from_stages([&stage])
                            .into_pipeline_layout_create_info(self.device.clone())
                            .unwrap(),
                    )
                    .unwrap();
                    ComputePipeline::new(
                        self.device.clone(),
                        None,
                        ComputePipelineCreateInfo::stage_layout(stage, layout),
                    )
                    .unwrap()
                };

                let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
                    self.device.clone(),
                    Default::default(),
                ));

                Ok(ComputePipelineContext {
                    pipeline,
                    compute_shader,
                    descriptor_set_allocator,
                })
            }
            None => Err(()),
        }
    }

    pub fn start_render_pass(
        self: &mut Self,
    ) -> Result<
        (
            AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
            SwapchainAcquireFuture,
            u32,
        ),
        (),
    > {
        match self.context.as_mut() {
            Some(context) => {
                let window_size = context.window.inner_size();
                if window_size.width == 0 || window_size.height == 0 {
                    return Err(());
                }
                context
                    .previous_frame_end
                    .as_mut()
                    .unwrap()
                    .cleanup_finished();
                if context.recreate_swapchain {
                    let (new_swapchain, new_images) = context
                        .swapchain
                        .recreate(SwapchainCreateInfo {
                            image_extent: window_size.into(),
                            ..context.swapchain.create_info()
                        })
                        .expect("failed to recreate swapchain");

                    context.swapchain = new_swapchain;
                    context.framebuffers =
                        window_size_dependent_setup(&new_images, &context.render_pass);
                    context.viewport.extent = window_size.into();
                    context.recreate_swapchain = false;
                }
                let (image_index, suboptimal, acquire_future) =
                    match acquire_next_image(context.swapchain.clone(), None)
                        .map_err(Validated::unwrap)
                    {
                        Ok(r) => r,
                        Err(VulkanError::OutOfDate) => {
                            context.recreate_swapchain = true;
                            return Err(());
                        }
                        Err(e) => panic!("failed to acquire next image: {e}"),
                    };
                if suboptimal {
                    context.recreate_swapchain = true;
                }
                let mut builder = AutoCommandBufferBuilder::primary(
                    self.command_buffer_allocator.clone(),
                    self.queue.queue_family_index(),
                    CommandBufferUsage::OneTimeSubmit,
                )
                .unwrap();
                builder
                    .begin_render_pass(
                        RenderPassBeginInfo {
                            clear_values: vec![Some([0.0, 0.0, 0.0, 1.0].into())],
                            ..RenderPassBeginInfo::framebuffer(
                                context.framebuffers[image_index as usize].clone(),
                            )
                        },
                        Default::default(),
                    )
                    .unwrap()
                    .set_viewport(0, [context.viewport.clone()].into_iter().collect())
                    .unwrap();
                Ok((builder, acquire_future, image_index))
            }
            None => Err(()),
        }
    }

    pub fn end_render_pass(
        self: &mut Self,
        mut builder: AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
        acquire_future: SwapchainAcquireFuture,
        image_index: u32,
    ) {
        match self.context.as_mut() {
            Some(context) => {
                builder.end_render_pass(Default::default()).unwrap();

                let command_buffer = builder.build().unwrap();
                let future = context
                    .previous_frame_end
                    .take()
                    .unwrap()
                    .join(acquire_future)
                    .then_execute(self.queue.clone(), command_buffer)
                    .unwrap()
                    .then_swapchain_present(
                        self.queue.clone(),
                        SwapchainPresentInfo::swapchain_image_index(
                            context.swapchain.clone(),
                            image_index,
                        ),
                    )
                    .then_signal_fence_and_flush();

                match future.map_err(Validated::unwrap) {
                    Ok(future) => {
                        context.previous_frame_end = Some(future.boxed());
                    }
                    Err(VulkanError::OutOfDate) => {
                        context.recreate_swapchain = true;
                        context.previous_frame_end = Some(sync::now(self.device.clone()).boxed());
                    }
                    Err(e) => {
                        println!("failed to flush future: {e}");
                        context.previous_frame_end = Some(sync::now(self.device.clone()).boxed());
                    }
                }
            }
            None => {}
        }
    }
}

fn window_size_dependent_setup(
    images: &[Arc<Image>],
    render_pass: &Arc<RenderPass>,
) -> Vec<Arc<Framebuffer>> {
    images
        .iter()
        .map(|image| {
            let view = ImageView::new_default(image.clone()).unwrap();

            Framebuffer::new(
                render_pass.clone(),
                FramebufferCreateInfo {
                    attachments: vec![view],
                    ..Default::default()
                },
            )
            .unwrap()
        })
        .collect::<Vec<_>>()
}

// use rand::Rng;
// fn generate_random_string(length: usize) -> String {
//     const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
//     let mut rng = rand::thread_rng();

//     (0..length)
//         .map(|_| {
//             let idx = rng.gen_range(0..ALPHABET.len());
//             ALPHABET[idx] as char
//         })
//         .collect()
// }
