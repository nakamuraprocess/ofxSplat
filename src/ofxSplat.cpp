#include "ofxSplat.h"
#include "ply.h"
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <limits>

namespace {
    // Path to the addon's shader folder, relative to bin/data.
    // Assumes the project lives 3 levels below the OF root (e.g. apps/myApps/myApp).
    const std::string kShaderPath = "../../../../../addons/ofxSplat/shaders/";

    // Number of floats per vertex in the interleaved attribute buffer
    constexpr int kDataSize = 59;

    // Must match 'scaler' in vert.glsl
    constexpr float kPositionScale = 300.0f;
}

//--------------------------------------------------------------
// pointCloud : PLY file name in bin/data
// maxSplats  : maximum number of splats to load (0 = no limit)
// minOpacity : splats with opacity (after sigmoid) below this are skipped
//--------------------------------------------------------------
void ofxSplat::setup(string pointCloud, size_t maxSplats, float minOpacity){
    if (!shader.load(kShaderPath + "vert.glsl", kShaderPath + "frag.glsl")) {
		cout << "ofxSplat: failed to load shaders from " << ofToDataPath(kShaderPath, true) << endl;
    }

    const std::string filename = ofToDataPath(pointCloud);
    ply::PlyFile ply(filename);

    // Create accessors
    const auto x = ply.accessor<float>("x");
    const auto y = ply.accessor<float>("y");
    const auto z = ply.accessor<float>("z");
    const auto opacity = ply.accessor<float>("opacity");
    const auto scale_0 = ply.accessor<float>("scale_0");
    const auto scale_1 = ply.accessor<float>("scale_1");
    const auto scale_2 = ply.accessor<float>("scale_2");
    const auto rot_qw = ply.accessor<float>("rot_0");
    const auto rot_qx = ply.accessor<float>("rot_1");
    const auto rot_qy = ply.accessor<float>("rot_2");
    const auto rot_qz = ply.accessor<float>("rot_3");
    // Spherical harmonics accessors
    const auto f_dc_0 = ply.accessor<float>("f_dc_0");
    const auto f_dc_1 = ply.accessor<float>("f_dc_1");
    const auto f_dc_2 = ply.accessor<float>("f_dc_2");

    // Create the f_rest accessors once and reuse them (much faster than per row)
    std::vector<ply::PlyAccessor<float>> sh;
    sh.reserve(45);
    for (size_t i = 0; i < 45; ++i){
        sh.push_back(ply.accessor<float>("f_rest_" + std::to_string(i)));
    }

    // ---- Select rows to load ----
    const size_t numRows = ply.num_vertices();

    // Pass 1: opacity filter
    std::vector<size_t> rows;
    rows.reserve(numRows);
    for (size_t row = 0; row < numRows; ++row) {
        const float op = 1.f / (1.f + std::exp(-opacity(row)));
        if (op >= minOpacity) rows.push_back(row);
    }

    // Pass 2: thin out evenly if still above the limit
    if (maxSplats > 0 && rows.size() > maxSplats) {
        std::vector<size_t> thinned;
        thinned.reserve(maxSplats);
        const double step = (double)rows.size() / (double)maxSplats;
        for (size_t i = 0; i < maxSplats; ++i) {
            thinned.push_back(rows[(size_t)(i * step)]);
        }
        rows.swap(thinned);
    }
	cout << "ofxSplat: loading " << rows.size() << " / " << numRows << " splats" << endl;

    // ---- Read splat data ----
    vertices.clear();
    vertices.reserve(rows.size());

    for (size_t row : rows) {
        VertexData temp;
        for (size_t i = 0; i < 45; ++i){
            temp.f_rest[i] = sh[i](row);
        }
        temp.x = x(row);
        temp.y = y(row);
        temp.z = z(row);

        temp.opacity = 1.f / (1.f + std::exp(-opacity(row)));
        temp.scale[0] = std::exp(scale_0(row));
        temp.scale[1] = std::exp(scale_1(row));
        temp.scale[2] = std::exp(scale_2(row));

        // Normalize the quaternion and quantize it the same way as the WebGL version
        glm::quat quaternion(rot_qx(row), rot_qy(row), rot_qz(row), rot_qw(row));
        glm::quat q = glm::normalize(quaternion);

        glm::vec4 scaled = glm::vec4(q.x, q.y, q.z, q.w) * 128.0f + 128.0f;
        glm::vec4 clipped = glm::clamp(scaled, glm::vec4(0.0f), glm::vec4(255.0f));

        const uint8_t bytes[4] = {
            static_cast<uint8_t>(clipped.z),
            static_cast<uint8_t>(clipped.w),
            static_cast<uint8_t>(clipped.x),
            static_cast<uint8_t>(clipped.y)
        };
        for (int k = 0; k < 4; ++k) {
            temp.rot[k] = (float)(bytes[k] - 128) / 128.0f;
        }

        temp.f_dc[0] = f_dc_0(row);
        temp.f_dc[1] = f_dc_1(row);
        temp.f_dc[2] = f_dc_2(row);

        vertices.push_back(temp);
    }

    if (vertices.empty()) {
		cout << "ofxSplat: no splats loaded from " << filename << endl;
        return;
    }

    // ---- Subtract the center ----
    glm::vec3 center(0.0f);
    for (const auto& v : vertices) {
        center += glm::vec3(v.x, v.y, v.z);
    }
    center /= (float)vertices.size();
    for (auto& v : vertices) {
        v.x -= center.x;
        v.y -= center.y;
        v.z -= center.z;
    }

    // ---- Build the interleaved attribute buffer ----
    std::vector<float> data;
    data.reserve(vertices.size() * 6 * kDataSize);   // avoid reallocation peaks

    for (size_t i = 0; i < vertices.size(); ++i) {
        const auto& v = vertices[i];

        const float r = v.f_dc[0];
        const float g = v.f_dc[1];
        const float b = v.f_dc[2];
        const float a = v.opacity;

        // Rotation matrix from quaternion (w, x, y, z)
        const double rot[4]   = { v.rot[0], v.rot[1], v.rot[2], v.rot[3] };
        const double scale[3] = { v.scale[0], v.scale[1], v.scale[2] };
        double M[9];
        M[0] = 1.0 - 2.0 * (rot[2] * rot[2] + rot[3] * rot[3]);
        M[1] = 2.0 * (rot[1] * rot[2] + rot[0] * rot[3]);
        M[2] = 2.0 * (rot[1] * rot[3] - rot[0] * rot[2]);
        M[3] = 2.0 * (rot[1] * rot[2] - rot[0] * rot[3]);
        M[4] = 1.0 - 2.0 * (rot[1] * rot[1] + rot[3] * rot[3]);
        M[5] = 2.0 * (rot[2] * rot[3] + rot[0] * rot[1]);
        M[6] = 2.0 * (rot[1] * rot[3] + rot[0] * rot[2]);
        M[7] = 2.0 * (rot[2] * rot[3] - rot[0] * rot[1]);
        M[8] = 1.0 - 2.0 * (rot[1] * rot[1] + rot[2] * rot[2]);

        // Apply scaling
        for (int j = 0; j < 9; ++j) {
            M[j] *= scale[j / 3];
        }

        // 3D covariance (upper triangle)
        float sigma[6];
        sigma[0] = M[0] * M[0] + M[3] * M[3] + M[6] * M[6];
        sigma[1] = M[0] * M[1] + M[3] * M[4] + M[6] * M[7];
        sigma[2] = M[0] * M[2] + M[3] * M[5] + M[6] * M[8];
        sigma[3] = M[1] * M[1] + M[4] * M[4] + M[7] * M[7];
        sigma[4] = M[1] * M[2] + M[4] * M[5] + M[7] * M[8];
        sigma[5] = M[2] * M[2] + M[5] * M[5] + M[8] * M[8];

        // Reorder f_rest from channel-major (RRR..GGG..BBB) to
        // interleaved (RGB, RGB, ...) as expected by the vertex shader
        float shi[45];
        for (int k = 0; k < 15; ++k) {
            shi[k * 3 + 0] = v.f_rest[k];        // R
            shi[k * 3 + 1] = v.f_rest[k + 15];   // G
            shi[k * 3 + 2] = v.f_rest[k + 30];   // B
        }

        // Layout (59 floats):
        //  customData1 : x, y, z, r
        //  customData2 : g, b, a, sigma0
        //  customData3 : sigma1, sigma2, sigma3
        //  sh0..sh11   : 45 SH coefficients, sigma4, sigma5, 0
        float customData[kDataSize];
        int n = 0;
        customData[n++] = v.x;
        customData[n++] = v.y;
        customData[n++] = v.z;
        customData[n++] = r;
        customData[n++] = g;
        customData[n++] = b;
        customData[n++] = a;
        customData[n++] = sigma[0];
        customData[n++] = sigma[1];
        customData[n++] = sigma[2];
        customData[n++] = sigma[3];
        for (int k = 0; k < 45; ++k) customData[n++] = shi[k];
        customData[n++] = sigma[4];
        customData[n++] = sigma[5];
        customData[n++] = 0.0f;

        // 6 vertices per splat (two triangles)
        for (int q = 0; q < 6; q++){
            data.insert(data.end(), customData, customData + kDataSize);
        }
    }

    // ---- Build the mesh (quad corners only; colors are not used by the shader) ----
    mesh.clear();
    mesh.setMode(OF_PRIMITIVE_TRIANGLES);
    mesh.getVertices().reserve(vertices.size() * 6);

    std::vector<ofIndexType> indices;
    indices.reserve(vertices.size() * 6);
    for (size_t i = 0; i < vertices.size(); i++) {
        mesh.addVertex(glm::vec3(-2, -2, 0));
        mesh.addVertex(glm::vec3( 2, -2, 0));
        mesh.addVertex(glm::vec3( 2,  2, 0));

        mesh.addVertex(glm::vec3(-2, -2, 0));
        mesh.addVertex(glm::vec3(-2,  2, 0));
        mesh.addVertex(glm::vec3( 2,  2, 0));

        for (int k = 0; k < 6; ++k) {
            indices.push_back((ofIndexType)(i * 6 + k));
        }
    }
    mesh.addIndices(indices);

    // ---- Upload custom attributes ----
    // Upload the interleaved data ONCE, then point each attribute into it
    // with an offset. (Calling setAttributeData with a shifted pointer reads
    // past the end of 'data' and duplicates the whole buffer per attribute.)
    splatBuffer.allocate(data, GL_STATIC_DRAW);

    const int stride = sizeof(float) * kDataSize;

    shader.begin();

    auto bindAttr = [&](const std::string& name, int numCoords, int floatOffset) {
        const int loc = shader.getAttributeLocation(name);
        if (loc < 0) {
			cout << "ofxSplat: attribute not found: " << name << endl;
            return;
        }
        mesh.getVbo().setAttributeBuffer(loc, splatBuffer, numCoords, stride,
                                         sizeof(float) * floatOffset);
    };

    bindAttr("customData1", 4, 0);
    bindAttr("customData2", 4, 4);
    bindAttr("customData3", 3, 8);

    // 12 vec4 attributes = 45 SH coefficients + sigma4 + sigma5 + padding
    for (int i = 0; i < 12; ++i) {
        bindAttr("sh" + std::to_string(i), 4, 11 + i * 4);
    }

    shader.end();

    mesh.enableIndices();

    // 'data' is a local vector and is released when setup() returns.

    // ---- Fit the camera to the data ----
    // Use the 90th percentile radius so stray outlier splats don't push the camera away
    std::vector<float> radii;
    radii.reserve(vertices.size());
    for (const auto& v : vertices) {
        const float rr = glm::length(glm::vec3(v.x, v.y, v.z));
        if (std::isfinite(rr)) radii.push_back(rr);   // skip NaN / Inf
    }
    float radius = 1.0f;
    if (!radii.empty()) {
        const size_t k = std::min(radii.size() - 1, (size_t)(radii.size() * 0.9));
        std::nth_element(radii.begin(), radii.begin() + k, radii.end());
        radius = std::max(radii[k] * kPositionScale, 0.001f);
    }
	cout << "ofxSplat: fit radius: " << radius << endl;

    cam.setTarget(glm::vec3(0.0f));
    cam.setDistance(radius * fitDistance);
    cam.setNearClip(radius * 0.001f);
    cam.setFarClip(radius * 100.0f);
}

//--------------------------------------------------------------
void ofxSplat::update(){
    // Shader hot-reload disabled. To enable it while editing shaders, uncomment:
    // if (ofGetFrameNum() % 60 == 0){
    //     shader.load(kShaderPath + "vert.glsl", kShaderPath + "frag.glsl");
    // }
}

//--------------------------------------------------------------
void ofxSplat::draw(){
    if (vertices.empty()) return;

    cam.begin();

    ofDisableDepthTest();
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    // Front-to-back blending (same as the WebGL version)
    glEnable(GL_BLEND);
    glBlendFuncSeparate(
        GL_ONE_MINUS_DST_ALPHA,
        GL_ONE,
        GL_ONE_MINUS_DST_ALPHA,
        GL_ONE);
    glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);

    shader.begin();

    // Model matrix: rotate 180 deg around X to convert from COLMAP (Y-down) to OF (Y-up)
    const glm::mat4 model = flipY
        ? glm::rotate(glm::mat4(1.0f), glm::pi<float>(), glm::vec3(1, 0, 0))
        : glm::mat4(1.0f);
    const glm::mat4 view = cam.getModelViewMatrix() * model;

    shader.setUniformMatrix4f("view", view);
    shader.setUniformMatrix4f("projection", cam.getProjectionMatrix());
    shader.setUniform1f("time", ofGetElapsedTimef());

    // Focal length in pixels. getFov() is the VERTICAL field of view,
    // and pixels are square, so fx == fy (both derived from the height).
    const float fov = cam.getFov();
    const float viewportWidth  = ofGetViewportWidth();
    const float viewportHeight = ofGetViewportHeight();
    const float focal = viewportHeight / (2.0f * tan(ofDegToRad(fov) / 2.0f));
    shader.setUniform2f("focal", focal, focal);
    shader.setUniform2f("viewport", viewportWidth, viewportHeight);

    // Camera position in model space (used for view-dependent SH color)
    const glm::vec3 camLocal = glm::vec3(glm::inverse(model) * glm::vec4(cam.getPosition(), 1.0f));
    shader.setUniform3f("cam_pos", camLocal);

    // Color grading
    shader.setUniform3f("tint", tint.r, tint.g, tint.b);
    shader.setUniform1f("brightness",  brightness);
    shader.setUniform1f("contrast",    contrast);
    shader.setUniform1f("saturation",  saturation);
    shader.setUniform1f("temperature", temperature);
    shader.setUniform1f("alphaScale",  alphaScale);

    // Debug switches
    shader.setUniform1i("legacyShOrder", legacyShOrder ? 1 : 0);

    // ---- Depth sort (16-bit counting sort, as in the WebGL version) ----
    const glm::mat4 projview = cam.getProjectionMatrix() * view;
    const size_t vertexCount = vertices.size();

    // Reuse buffers across frames to avoid per-frame allocations
    depths.resize(vertexCount);

    int32_t maxDepth = std::numeric_limits<int32_t>::min();
    int32_t minDepth = std::numeric_limits<int32_t>::max();

    for (size_t i = 0; i < vertexCount; i++) {
        const auto& v = vertices[i];
        const int32_t d = (int32_t)((projview[0][2] * v.x +
                                     projview[1][2] * v.y +
                                     projview[2][2] * v.z) * 4096.0f);
        depths[i] = d;
        maxDepth = std::max(maxDepth, d);
        minDepth = std::min(minDepth, d);
    }

    const double depthRange = (double)maxDepth - (double)minDepth;
    const double depthInv = (depthRange > 0) ? ((256.0 * 256.0 - 1) / depthRange) : 1.0;

    counts.assign(256 * 256, 0);
    for (size_t i = 0; i < vertexCount; i++) {
        int32_t nd = (int32_t)((depths[i] - minDepth) * depthInv);
        nd = std::max(0, std::min(nd, 256 * 256 - 1));
        depths[i] = nd;   // store normalized depth for the second pass
        counts[nd]++;
    }

    starts.resize(256 * 256);
    uint32_t total = 0;
    for (int i = 0; i < 256 * 256; i++) {
        starts[i] = total;
        total += counts[i];
    }

    sortedIndices.resize(vertexCount * 6);
    for (size_t i = 0; i < vertexCount; i++) {
        const uint32_t pos = starts[depths[i]]++;
        const ofIndexType base = (ofIndexType)(i * 6);
        for (int k = 0; k < 6; ++k) {
            sortedIndices[pos * 6 + k] = base + k;
        }
    }

    mesh.getVbo().updateIndexData(sortedIndices.data(), (int)sortedIndices.size());

    mesh.draw();
    shader.end();

    cam.end();

    // Composite the background behind the splats.
    // With front-to-back blending, dst alpha holds the accumulated coverage,
    // so the background is added only where splats are not opaque.
    ofPushStyle();
    ofSetColor(bgColor);
    glBlendFuncSeparate(GL_ONE_MINUS_DST_ALPHA, GL_ONE,
                        GL_ONE_MINUS_DST_ALPHA, GL_ONE);
    ofDrawRectangle(0, 0, ofGetWidth(), ofGetHeight());
    ofPopStyle();
    ofEnableAlphaBlending();   // restore OF's default blend mode
}
