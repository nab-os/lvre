use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use cosmic_text::{Attrs, CacheKey, FontSystem, Metrics, Shaping, SwashCache};
use glam::{Mat4, Vec2};
use guillotiere::{AtlasAllocator, size2};
use smallvec::SmallVec;
use vulkano::buffer::{Buffer, BufferContents, BufferCreateInfo, BufferUsage, Subbuffer};
use vulkano::command_buffer::{
    AutoCommandBufferBuilder, CommandBufferUsage, CopyBufferToImageInfo, PrimaryAutoCommandBuffer,
    allocator::StandardCommandBufferAllocator,
};
use vulkano::descriptor_set::{
    DescriptorSet, WriteDescriptorSet, allocator::StandardDescriptorSetAllocator,
};
use vulkano::device::{Device, Queue};
use vulkano::format::Format;
use vulkano::image::{
    Image, ImageAspects, ImageCreateInfo, ImageSubresourceLayers, ImageType, ImageUsage,
    sampler::{Filter, Sampler, SamplerAddressMode, SamplerCreateInfo, SamplerReductionMode},
    view::ImageView,
};
use vulkano::memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator};
use vulkano::pipeline::{
    DynamicState, GraphicsPipeline, Pipeline, PipelineBindPoint, PipelineLayout,
    PipelineShaderStageCreateInfo,
    graphics::{
        GraphicsPipelineCreateInfo,
        color_blend::{AttachmentBlend, ColorBlendAttachmentState, ColorBlendState},
        input_assembly::{InputAssemblyState, PrimitiveTopology},
        multisample::MultisampleState,
        rasterization::RasterizationState,
        vertex_input::{Vertex, VertexDefinition},
        viewport::ViewportState,
    },
    layout::PipelineDescriptorSetLayoutCreateInfo,
};
use vulkano::render_pass::{RenderPass, Subpass};
use vulkano::sync::{self, GpuFuture};

const ATLAS_SIZE: usize = 1024;

#[derive(Clone)]
pub struct FontEngine {
    font_system: Arc<Mutex<FontSystem>>,
    swash_cache: Arc<Mutex<SwashCache>>,
    uv_cache: Arc<Mutex<HashMap<CacheKey, [f32; 4]>>>,
    atlas_allocator: Arc<Mutex<AtlasAllocator>>,
    atlas_image: Arc<Image>,
    atlas_texture: Arc<ImageView>,
    atlas_texture_sampler: Arc<Sampler>,
    memory_allocator: Arc<StandardMemoryAllocator>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,
    pipeline: Arc<GraphicsPipeline>,
}

#[derive(Clone)]
pub struct Text {
    vertex_buffer: Subbuffer<[MyVertex]>,
    pub position: Vec2,
}

#[derive(Clone, Copy, Vertex, BufferContents, Debug)]
#[repr(C)]
struct MyVertex {
    #[format(R32G32_SFLOAT)]
    position: [f32; 2],

    #[format(R32G32_SFLOAT)]
    uv: [f32; 2],
}

impl FontEngine {
    pub fn new(device: Arc<Device>, render_pass: Arc<RenderPass>) -> Self {
        let font_system = Arc::new(Mutex::new(FontSystem::new()));
        let swash_cache = Arc::new(Mutex::new(SwashCache::new()));

        let uv_cache = Arc::new(Mutex::new(HashMap::new()));

        let memory_allocator = Arc::new(StandardMemoryAllocator::new_default(device.clone()));
        let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let atlas_allocator = Arc::new(Mutex::new(AtlasAllocator::new(size2(
            ATLAS_SIZE as i32,
            ATLAS_SIZE as i32,
        ))));

        let (atlas_image, atlas_texture) = {
            let extent = [ATLAS_SIZE as u32, ATLAS_SIZE as u32, 1];

            let image = Image::new(
                memory_allocator.clone(),
                ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: Format::R8_UNORM,
                    extent,
                    usage: ImageUsage::TRANSFER_DST | ImageUsage::SAMPLED | ImageUsage::STORAGE,
                    ..Default::default()
                },
                AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_HOST,
                    ..Default::default()
                },
            )
            .unwrap();

            (image.clone(), ImageView::new_default(image).unwrap())
        };

        let atlas_texture_sampler = Sampler::new(
            device.clone(),
            SamplerCreateInfo {
                address_mode: [SamplerAddressMode::Repeat; 3],
                min_filter: Filter::Linear,
                mag_filter: Filter::Linear,
                reduction_mode: SamplerReductionMode::WeightedAverage,
                ..Default::default()
            },
        )
        .unwrap();

        let pipeline = {
            let vs = vs::load(device.clone())
                .unwrap()
                .entry_point("main")
                .unwrap();
            let fs = fs::load(device.clone())
                .unwrap()
                .entry_point("main")
                .unwrap();
            let vertex_input_state = MyVertex::per_vertex().definition(&vs).unwrap();
            let stages = [
                PipelineShaderStageCreateInfo::new(vs),
                PipelineShaderStageCreateInfo::new(fs),
            ];
            let layout = PipelineLayout::new(
                device.clone(),
                PipelineDescriptorSetLayoutCreateInfo::from_stages(&stages)
                    .into_pipeline_layout_create_info(device.clone())
                    .unwrap(),
            )
            .unwrap();
            let subpass = Subpass::from(render_pass.clone(), 0).unwrap();

            GraphicsPipeline::new(
                device.clone(),
                None,
                GraphicsPipelineCreateInfo {
                    stages: stages.into_iter().collect(),
                    vertex_input_state: Some(vertex_input_state),
                    input_assembly_state: Some(InputAssemblyState {
                        topology: PrimitiveTopology::TriangleList,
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

        FontEngine {
            font_system,
            swash_cache,
            uv_cache,
            atlas_allocator,
            atlas_image,
            atlas_texture,
            atlas_texture_sampler,
            memory_allocator,
            command_buffer_allocator,
            descriptor_set_allocator,
            pipeline,
        }
    }

    pub fn new_text(
        self: &Self,
        device: Arc<Device>,
        queue: Arc<Queue>,
        text: String,
    ) -> Option<Text> {
        let mut font_system = self.font_system.lock().unwrap();

        let metrics = Metrics::new(20.0, 30.0);

        let mut buffer = cosmic_text::Buffer::new(&mut font_system, metrics);

        // Set size of text area
        buffer.set_size(&mut font_system, Some(1920.0), Some(1080.0));

        // Set text
        buffer.set_text(
            &mut font_system,
            text.as_str(),
            &Attrs::new(),
            Shaping::Advanced,
            None,
        );

        // Layout
        buffer.shape_until_scroll(&mut font_system, true);

        let mut swash_cache = self.swash_cache.lock().unwrap();
        let mut uv_cache = self.uv_cache.lock().unwrap();
        let mut atlas_allocator = self.atlas_allocator.lock().unwrap();

        let mut vertices: Vec<MyVertex> = Vec::new();
        let mut cmd = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();
        for run in buffer.layout_runs() {
            for glyph in run.glyphs.iter() {
                // uncertain about physical
                let physical_glyph = glyph.physical((0.0, 0.0), 1.0);
                if let Some(image) =
                    swash_cache.get_image(&mut font_system, physical_glyph.cache_key)
                {
                    let uv = match uv_cache.get(&physical_glyph.cache_key) {
                        Some(uv) => *uv,
                        None => {
                            let width = image.placement.width as i32;
                            let height = image.placement.height as i32;

                            // Allocate space in atlas
                            let allocation = match atlas_allocator.allocate(size2(width, height)) {
                                Some(a) => a,
                                None => continue,
                            };

                            let rect = allocation.rectangle;

                            let atlas_x = rect.min.x;
                            let atlas_y = rect.min.y;

                            let staging_buffer = Buffer::from_iter(
                                self.memory_allocator.clone(),
                                BufferCreateInfo {
                                    usage: BufferUsage::TRANSFER_SRC,
                                    ..Default::default()
                                },
                                AllocationCreateInfo {
                                    memory_type_filter: MemoryTypeFilter::PREFER_HOST
                                        | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                                    ..Default::default()
                                },
                                image.data.iter().cloned(),
                            )
                            .unwrap();

                            let mut copy_buffer_to_image_info = CopyBufferToImageInfo::buffer_image(
                                staging_buffer.clone(),
                                self.atlas_image.clone(),
                            );
                            copy_buffer_to_image_info.regions =
                                SmallVec::from_buf([vulkano::command_buffer::BufferImageCopy {
                                    image_subresource: ImageSubresourceLayers {
                                        aspects: ImageAspects::COLOR,
                                        mip_level: 0,
                                        array_layers: 0..1,
                                    },
                                    image_offset: [atlas_x as u32, atlas_y as u32, 0],
                                    image_extent: [width as u32, height as u32, 1],
                                    ..Default::default()
                                }]);
                            cmd.copy_buffer_to_image(copy_buffer_to_image_info).unwrap();

                            // ---- UV COORDINATES ----
                            let u0 = atlas_x as f32 / ATLAS_SIZE as f32;
                            let v0 = atlas_y as f32 / ATLAS_SIZE as f32;
                            let u1 = (atlas_x + width) as f32 / ATLAS_SIZE as f32;
                            let v1 = (atlas_y + height) as f32 / ATLAS_SIZE as f32;
                            let uv = [u0, v0, u1, v1];
                            uv_cache.insert(physical_glyph.cache_key, uv);

                            uv
                        }
                    };

                    // ---- SCREEN POSITION ----
                    let placement = &image.placement;

                    let x = glyph.x + placement.left as f32;
                    let y = glyph.y - placement.top as f32 + run.line_y;

                    let w = placement.width as f32;
                    let h = placement.height as f32;

                    vertices.extend(glyph_to_quad(x, y, w, h, uv));
                }
            }
        }
        drop(swash_cache);
        drop(uv_cache);
        drop(font_system);
        drop(atlas_allocator);

        let command_buffer = cmd.build().unwrap();

        let future = sync::now(device.clone())
            .then_execute(queue.clone(), command_buffer)
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap();

        future.wait(None).unwrap();

        let vertex_buffer = Buffer::from_iter(
            self.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::VERTEX_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            vertices,
        )
        .unwrap();

        Some(Text {
            vertex_buffer,
            position: Vec2::new(0.0, 0.0),
        })
    }

    pub fn render_text(
        self: &Self,
        builder: &mut AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
        projection: Mat4,
        text: Text,
    ) {
        let layout = self.pipeline.layout().set_layouts()[0].clone();
        let descriptor_set = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            layout.clone(),
            [
                WriteDescriptorSet::image_view(0, self.atlas_texture.clone()),
                WriteDescriptorSet::sampler(1, self.atlas_texture_sampler.clone()),
            ],
            [],
        )
        .unwrap();

        let push_constants = fs::PushConstantData {
            projection: projection.to_cols_array_2d(),
            global_position: text.position.to_array(),
            color: [1.0, 0.0, 0.0, 1.0],
        };

        builder
            .bind_pipeline_graphics(self.pipeline.clone())
            .unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Graphics,
                self.pipeline.layout().clone(),
                0,
                descriptor_set.clone(),
            )
            .unwrap()
            .bind_vertex_buffers(0, text.vertex_buffer.clone())
            .unwrap()
            .push_constants(self.pipeline.layout().clone(), 0, push_constants)
            .unwrap();
        unsafe { builder.draw(text.vertex_buffer.len() as u32, 1, 0, 0) }.unwrap();
    }
}

fn glyph_to_quad(x: f32, y: f32, w: f32, h: f32, uv: [f32; 4]) -> Vec<MyVertex> {
    let [u0, v0, u1, v1] = uv;

    vec![
        MyVertex {
            position: [x, y],
            uv: [u0, v0],
        },
        MyVertex {
            position: [x + w, y],
            uv: [u1, v0],
        },
        MyVertex {
            position: [x + w, y + h],
            uv: [u1, v1],
        },
        MyVertex {
            position: [x, y],
            uv: [u0, v0],
        },
        MyVertex {
            position: [x + w, y + h],
            uv: [u1, v1],
        },
        MyVertex {
            position: [x, y + h],
            uv: [u0, v1],
        },
    ]
}

mod vs {
    vulkano_shaders::shader! {
        ty: "vertex",
        path: "src/text_vertex.glsl",
        include: ["."],
    }
}

mod fs {
    vulkano_shaders::shader! {
        ty: "fragment",
        path: "src/text_fragment.glsl",
        include: ["."],
    }
}
