#include "ofApp.h"

//--------------------------------------------------------------
void ofApp::setup() {
    ofSetFrameRate(60);

    splat.fitDistance = 1.0f;
	splat.setup("cluster fly XXL.ply", 0.0f, 0.0f);

    // ---- Color grading parameters ----
    colorGroup.setName("Color");
    colorGroup.add(tint.set("tint", ofColor(255, 255, 255), ofColor(0, 0, 0), ofColor(255, 255, 255)));
    colorGroup.add(brightness.set("brightness", 0.0f, -1.0f, 1.0f));
    colorGroup.add(contrast.set("contrast", 1.0f, 0.0f, 3.0f));
    colorGroup.add(saturation.set("saturation", 1.0f, 0.0f, 3.0f));
    colorGroup.add(temperature.set("temperature", 0.0f, -0.5f, 0.5f));
    colorGroup.add(alphaScale.set("alpha", 1.0f, 0.0f, 3.0f));

    // ---- View parameters ----
    viewGroup.setName("View");
    viewGroup.add(bgColor.set("background", ofColor(60, 60, 60), ofColor(0, 0, 0), ofColor(255, 255, 255)));
    viewGroup.add(flipY.set("flip Y", true));
    viewGroup.add(splatScale.set("splat scale", 1.0f, 0.1f, 5.0f));

    gui.setup("ofxSplat", "settings.xml");
    gui.add(colorGroup);
    gui.add(viewGroup);

    // ---- Debug: reproduce the original color bugs ----
    debugGroup.setName("Debug (original bugs)");
    debugGroup.add(legacyShOrder.set("legacy SH order", false));
    gui.add(debugGroup);
    gui.add(resetButton.setup("reset color"));
    resetButton.addListener(this, &ofApp::resetColor);

    // Restore the last saved values if settings.xml exists
    if (ofFile::doesFileExist("settings.xml")) {
        gui.loadFromFile("settings.xml");
    }
}

//--------------------------------------------------------------
void ofApp::update() {
    // Push GUI values to the splat renderer every frame
    splat.tint        = ofFloatColor(tint.get());
    splat.brightness  = brightness;
    splat.contrast    = contrast;
    splat.saturation  = saturation;
    splat.temperature = temperature;
    splat.alphaScale  = alphaScale;
    splat.bgColor     = ofFloatColor(bgColor.get());
    splat.flipY       = flipY;
    splat.splatScale = splatScale;
    splat.legacyShOrder = legacyShOrder;

    // Don't rotate the camera while dragging GUI sliders
    const bool overGui = showGui && gui.getShape().inside(ofGetMouseX(), ofGetMouseY());
    if (overGui && splat.cam.getMouseInputEnabled()) {
        splat.cam.disableMouseInput();
    } else if (!overGui && !splat.cam.getMouseInputEnabled() && !ofGetMousePressed()) {
        splat.cam.enableMouseInput();
    }

    splat.update();
}

//--------------------------------------------------------------
void ofApp::draw() {
    // splat.draw() clears the screen, so draw it first
    splat.draw();

    if (showGui) {
        gui.draw();
        ofDrawBitmapStringHighlight(
            "fps: " + ofToString(ofGetFrameRate(), 1) + "   [g] GUI  [s] save",
            10, ofGetHeight() - 10);
    }
}

//--------------------------------------------------------------
void ofApp::keyPressed(int key) {
    if (key == 'g') showGui = !showGui;          // toggle GUI
    if (key == 's') gui.saveToFile("settings.xml");  // save current values
}

//--------------------------------------------------------------
void ofApp::resetColor() {
    tint        = ofColor(255, 255, 255);
    brightness  = 0.0f;
    contrast    = 1.0f;
    saturation  = 1.0f;
    temperature = 0.0f;
    alphaScale  = 1.0f;
}
