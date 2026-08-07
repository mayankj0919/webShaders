"""
shader_engine.py — ModernGL headless GPU renderer.

Manages a headless OpenGL context, compiles GLSL fragment shaders,
uploads webcam frames as textures, renders fullscreen quads, and reads
the result back into numpy arrays for OpenCV consumption.
"""

import os
import numpy as np
import moderngl


# Shared vertex shader — passes position and UV to fragment shader
VERTEX_SHADER = """
#version 330 core
in vec2 in_pos;
in vec2 in_uv;
out vec2 fragCoord;
void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
    fragCoord = in_uv;
}
"""

# Directory containing .frag files
SHADER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shaders")


class ShaderEngine:
    """
    GPU-accelerated shader renderer using ModernGL.

    Creates a headless OpenGL context, compiles fragment shaders from
    .frag files, and provides a `render()` method that takes numpy frames
    in and returns numpy frames out.
    """

    def __init__(self):
        # Create headless OpenGL context
        self._ctx = moderngl.create_context(standalone=True)

        # Fullscreen quad (TRIANGLE_STRIP, 4 vertices)
        # Positions in clip space [-1, 1], UVs in [0, 1]
        vertices = np.array([
            # pos.x  pos.y   uv.u  uv.v
            -1.0,   -1.0,    0.0,  0.0,
            +1.0,   -1.0,    1.0,  0.0,
            -1.0,   +1.0,    0.0,  1.0,
            +1.0,   +1.0,    1.0,  1.0,
        ], dtype="f4")

        self._vbo = self._ctx.buffer(vertices.tobytes())

        # Compiled shader programs: {name: moderngl.Program}
        self._programs = {}

        # VAOs per program (because VAO binds to a specific program)
        self._vaos = {}

        # Current FBO + texture (re-created on size change)
        self._fbo = None
        self._fbo_texture = None
        self._fbo_size = (0, 0)

        # Webcam input texture (re-created on size change)
        self._input_texture = None
        self._input_size = (0, 0)

        # Pre-compile all shaders found in the shaders/ directory
        self._compile_all_shaders()

    def _compile_all_shaders(self):
        """Discover and compile all .frag files in the shaders/ directory."""
        if not os.path.isdir(SHADER_DIR):
            print(f"[WARN] Shader directory not found: {SHADER_DIR}")
            return

        for filename in os.listdir(SHADER_DIR):
            if filename.endswith(".frag"):
                name = filename[:-5]  # Strip .frag extension
                filepath = os.path.join(SHADER_DIR, filename)
                self._compile_shader(name, filepath)

    def _compile_shader(self, name, filepath):
        """Compile a single fragment shader and cache the program + VAO."""
        with open(filepath, "r") as f:
            frag_source = f.read()

        try:
            program = self._ctx.program(
                vertex_shader=VERTEX_SHADER,
                fragment_shader=frag_source,
            )
            self._programs[name] = program

            # Create a VAO for this program
            vao = self._ctx.vertex_array(
                program,
                [(self._vbo, "2f 2f", "in_pos", "in_uv")],
            )
            self._vaos[name] = vao

            print(f"[GPU] Compiled shader: {name}")
        except Exception as e:
            print(f"[ERROR] Failed to compile shader '{name}': {e}")

    def _ensure_fbo(self, width, height):
        """Create or resize the output framebuffer."""
        if self._fbo_size == (width, height) and self._fbo is not None:
            return

        # Release old resources
        if self._fbo_texture is not None:
            self._fbo_texture.release()
        if self._fbo is not None:
            self._fbo.release()

        # Create new texture + FBO
        self._fbo_texture = self._ctx.texture((width, height), components=3)
        self._fbo = self._ctx.framebuffer(color_attachments=[self._fbo_texture])
        self._fbo_size = (width, height)

    def _upload_texture(self, frame_rgb):
        """
        Upload a numpy RGB frame to the GPU as a texture.

        Args:
            frame_rgb: numpy array (H, W, 3) dtype=uint8, RGB format.
        """
        h, w = frame_rgb.shape[:2]

        if self._input_size != (w, h) or self._input_texture is None:
            # Release old texture
            if self._input_texture is not None:
                self._input_texture.release()
            self._input_texture = self._ctx.texture((w, h), components=3)
            self._input_texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._input_size = (w, h)

        # Upload pixel data (must be contiguous)
        data = np.ascontiguousarray(np.flipud(frame_rgb))
        self._input_texture.write(data.tobytes())

    def render(self, shader_name, width, height, time_val, frame_rgb=None):
        """
        Render a shader effect and return the result as a numpy RGB array.

        Args:
            shader_name: Name of the shader (e.g., "plasma", "glitch")
            width: Output width in pixels.
            height: Output height in pixels.
            time_val: Elapsed time in seconds (drives iTime uniform).
            frame_rgb: Optional webcam region as numpy RGB uint8 array.
                       Required for shaders that sample tex0.

        Returns:
            numpy array (height, width, 3) dtype=uint8, RGB format.
        """
        if shader_name not in self._programs:
            # Fallback: return black frame
            return np.zeros((height, width, 3), dtype=np.uint8)

        program = self._programs[shader_name]
        vao = self._vaos[shader_name]

        # Ensure FBO is the right size
        self._ensure_fbo(width, height)

        # Upload webcam texture if provided
        if frame_rgb is not None:
            self._upload_texture(frame_rgb)

        # Bind FBO
        self._fbo.use()
        self._ctx.viewport = (0, 0, width, height)
        self._fbo.clear(0.0, 0.0, 0.0, 1.0)

        # Set uniforms
        if "iTime" in program:
            program["iTime"].value = time_val
        if "iResolution" in program:
            program["iResolution"].value = (float(width), float(height))

        # Bind input texture to texture unit 0
        if "tex0" in program and self._input_texture is not None:
            self._input_texture.use(location=0)
            program["tex0"].value = 0

        # Render fullscreen quad
        vao.render(moderngl.TRIANGLE_STRIP)

        # Read back the framebuffer
        data = self._fbo.read(components=3)
        result = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)

        # Flip vertically (OpenGL origin is bottom-left)
        result = np.flipud(result).copy()

        return result

    @property
    def available_shaders(self):
        """Return list of compiled shader names."""
        return list(self._programs.keys())

    def release(self):
        """Release all GPU resources."""
        for vao in self._vaos.values():
            vao.release()
        for prog in self._programs.values():
            prog.release()
        if self._input_texture is not None:
            self._input_texture.release()
        if self._fbo_texture is not None:
            self._fbo_texture.release()
        if self._fbo is not None:
            self._fbo.release()
        self._vbo.release()
        self._ctx.release()
        print("[GPU] ShaderEngine released.")
