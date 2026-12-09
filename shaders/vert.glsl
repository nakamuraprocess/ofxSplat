// Adapted from https://github.com/antimatter15/splat
#version 150

precision highp float;

in vec3 position;
in vec3 color;
in vec4 customData1;   // x, y, z, r
in vec4 customData2;   // g, b, a, sigma0
in vec3 customData3;   // sigma1, sigma2, sigma3

// 45 SH coefficients (RGB-interleaved) + sigma4 + sigma5 + padding
in vec4 sh0;
in vec4 sh1;
in vec4 sh2;
in vec4 sh3;
in vec4 sh4;
in vec4 sh5;
in vec4 sh6;
in vec4 sh7;
in vec4 sh8;
in vec4 sh9;
in vec4 sh10;
in vec4 sh11;

out vec4 vColor;
out vec2 vPosition;

uniform mat4 projection, view;
uniform vec2 focal;
uniform vec2 viewport;
uniform vec3 cam_pos;       // camera position in model space

// Color grading controls
uniform vec3  tint;         // multiply color (1,1,1 = unchanged)
uniform float brightness;   // added offset (0 = unchanged)
uniform float contrast;     // 1 = unchanged
uniform float saturation;   // 1 = unchanged, 0 = grayscale
uniform float temperature;  // -0.5 (cool) .. 0.5 (warm), 0 = unchanged
uniform float alphaScale;   // multiply opacity (1 = unchanged)

uniform float splatScale;   // 1 = original size, >1 = softer / blurrier

// Debug switches to reproduce the original (buggy) color behavior
uniform bool legacyShOrder; // read f_rest as if it were RGB-interleaved

uniform bool antiAliased;   // data trained with anti-aliasing (e.g. Postshot anti_aliasing=1)

uniform float time;

// SH coefficients (filled in main() by buildSH)
vec3 sh[16];

const float SH_C0 = 0.28209479177387814;
const float SH_C1 = 0.4886025119029199;
const float SH_C2[5] = float[5](
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396
);
const float SH_C3[7] = float[7](
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435
);

// Read the 45 SH floats (stored RGB-interleaved by ofxSplat.cpp) into a flat array
void loadFlatSH(out float f[45]) {
    vec4 s[12] = vec4[12](sh0, sh1, sh2, sh3, sh4, sh5, sh6, sh7, sh8, sh9, sh10, sh11);
    for (int i = 0; i < 45; ++i) {
        f[i] = s[i / 4][i % 4];
    }
}

void buildSH() {
    float f[45];
    loadFlatSH(f);

    // DC term
    sh[0] = vec3(customData1.a, customData2.x, customData2.y);

    for (int k = 0; k < 15; ++k) {
        if (!legacyShOrder) {
            // Correct: coefficient k as (R, G, B)
            sh[k + 1] = vec3(f[k * 3 + 0], f[k * 3 + 1], f[k * 3 + 2]);
        } else {
            // Legacy bug: take original f_rest[3k .. 3k+2] in file order.
            // Original f_rest[j] (j = ch*15 + m) is stored at f[m*3 + ch].
            vec3 v;
            for (int c = 0; c < 3; ++c) {
                int j = k * 3 + c;
                v[c] = f[(j % 15) * 3 + (j / 15)];
            }
            sh[k + 1] = v;
        }
    }
}

vec3 compute_color_from_sh(vec3 worldPos, vec3 camPos) {
    vec3 dir = normalize(worldPos - camPos);
    vec3 result = SH_C0 * sh[0];

    float x = dir.x;
    float y = dir.y;
    float z = dir.z;

    // degree 1
    result += SH_C1 * (-y * sh[1] + z * sh[2] - x * sh[3]);

    float xx = x * x;
    float yy = y * y;
    float zz = z * z;
    float xy = x * y;
    float xz = x * z;
    float yz = y * z;

    // degree 2
    result +=
        SH_C2[0] * xy * sh[4] +
        SH_C2[1] * yz * sh[5] +
        SH_C2[2] * (2.0 * zz - xx - yy) * sh[6] +
        SH_C2[3] * xz * sh[7] +
        SH_C2[4] * (xx - yy) * sh[8];

    // degree 3
    result +=
        SH_C3[0] * y * (3.0 * xx - yy) * sh[9] +
        SH_C3[1] * xy * z * sh[10] +
        SH_C3[2] * y * (4.0 * zz - xx - yy) * sh[11] +
        SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh[12] +
        SH_C3[4] * x * (4.0 * zz - xx - yy) * sh[13] +
        SH_C3[5] * z * (xx - yy) * sh[14] +
        SH_C3[6] * x * (xx - 3.0 * yy) * sh[15];

    result += 0.5;

    return max(result, vec3(0.0));
}

vec3 applyColorGrading(vec3 c) {
    // temperature: shift toward orange (warm) or blue (cool)
    c += vec3(temperature, 0.0, -temperature) * 0.5;

    // tint
    c *= tint;

    // brightness / contrast (pivot at mid gray)
    c = (c - 0.5) * contrast + 0.5 + brightness;

    // saturation (Rec.709 luminance)
    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = mix(vec3(luma), c, saturation);

    return clamp(c, 0.0, 1.0);
}

void main () {
    buildSH();

    // Pull the data out of the custom attributes
    float x = customData1.x;
    float y = customData1.y;
    float z = customData1.z;
    float a = customData2.z;

    float sigma0 = customData2.a;
    float sigma1 = customData3.x;
    float sigma2 = customData3.y;
    float sigma3 = customData3.z;
    float sigma4 = sh11.g;
    float sigma5 = sh11.b;

    // Scale factor that helps since the points are so small
    // (must match the value used in ofxSplat.cpp for camera fitting)
    float scaler = 300.;

    vec4 cen = vec4(x, y, z, 0) * scaler;
    vec4 cam = view * vec4(cen.xyz, 1.);

    vec4 pos2d = projection * cam;
    float clip = 1.2 * pos2d.w;
    if (pos2d.z < -clip || pos2d.x < -clip || pos2d.x > clip || pos2d.y < -clip || pos2d.y > clip) {
        // Outside the view: move the vertex outside the clip volume
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        return;
    }

    // 3D covariance
    mat3 Vrk = mat3(sigma0, sigma1, sigma2,
                    sigma1, sigma3, sigma4,
                    sigma2, sigma4, sigma5);

    // Jacobian of the perspective projection
    mat3 J = mat3(
        focal.x / cam.z, 0., -(focal.x * cam.x) / (cam.z * cam.z),
        0., -focal.y / cam.z, (focal.y * cam.y) / (cam.z * cam.z),
        0., 0., 0.
    );

    mat3 T = transpose(mat3(view)) * J;
    mat3 cov2d = transpose(T) * Vrk * T;

    // Low-pass filter: dilate the 2D covariance by 0.3 px^2 (standard 3DGS).
    // cov2d is in units of (pixels / scaler)^2, so convert 0.3 px^2 accordingly.
    float det0 = cov2d[0][0] * cov2d[1][1] - cov2d[0][1] * cov2d[0][1];
    float dilation = 0.3 / (scaler * scaler);
    cov2d[0][0] += dilation;
    cov2d[1][1] += dilation;
    float det1 = cov2d[0][0] * cov2d[1][1] - cov2d[0][1] * cov2d[0][1];

    // Anti-aliased data: compensate opacity for the dilation (Mip-Splatting style)
    if (antiAliased) {
        a *= sqrt(max(det0 / det1, 0.0));
    }

    float mid = (cov2d[0][0] + cov2d[1][1]) / 2.0;
    float radius = length(vec2((cov2d[0][0] - cov2d[1][1]) / 2.0, cov2d[0][1]));
    float lambda1 = mid + radius, lambda2 = mid - radius;

    if (lambda2 < 0.0) {
        // Degenerate covariance: move the vertex outside the clip volume
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        return;
    }
    vec2 diagonalVector = normalize(vec2(-cov2d[0][1], lambda1 - cov2d[0][0]));

    vec2 majorAxis = min(sqrt(2.0 * lambda1), 2048.0) * diagonalVector;
    vec2 minorAxis = min(sqrt(2.0 * lambda2), 2048.0) * vec2(diagonalVector.y, -diagonalVector.x);

    vec2 vCenter = vec2(pos2d) / pos2d.w;

    // View-dependent color from spherical harmonics
    vec3 col = compute_color_from_sh(cen.xyz, cam_pos);

    col = applyColorGrading(col);
    vColor = vec4(col, clamp(a * alphaScale, 0.0, 1.0));

    vPosition = position.xy;

    // Not sure about the 2 here, but the splats looked small without it
    vec2 axis1 = majorAxis * splatScale;
    vec2 axis2 = minorAxis * splatScale;
    gl_Position = vec4(
        vCenter
        + position.x * scaler * 2. * axis1 / viewport
        + position.y * scaler * 2. * axis2 / viewport, 0.0, 1.0);
}
