// Hyprnux (hyprnux-camera-ov08x40): the browser takes the camera from
// PipeWire, where libcamera drives it, instead of the raw V4L2 nodes of the
// Intel IPU, which give no picture. Firefox and Zen ship this pref off. It is
// a default value only, read when the browser starts: about:config can still
// turn it off.
pref("media.webrtc.camera.allow-pipewire", true);
