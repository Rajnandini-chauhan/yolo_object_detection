// ---------------------------------------------------------------
// Tab switching
// ---------------------------------------------------------------
const tabBtns = document.querySelectorAll(".tab-btn");
const tabContents = document.querySelectorAll(".tab-content");

tabBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    tabBtns.forEach((b) => b.classList.remove("active"));
    tabContents.forEach((c) => c.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
    // stop webcam if navigating away
    if (btn.dataset.tab !== "webcam-tab") stopWebcamStream();
  });
});

function renderCounts(container, counts) {
  container.innerHTML = "";
  Object.entries(counts).forEach(([label, count]) => {
    const span = document.createElement("span");
    span.className = "badge";
    span.innerHTML = `${label}: <b>${count}</b>`;
    container.appendChild(span);
  });
}

function renderDetectionList(container, detections) {
  container.innerHTML = "";
  detections.forEach((d) => {
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML = `<span>${d.label}</span><span>${(d.confidence * 100).toFixed(1)}%</span>`;
    container.appendChild(row);
  });
}

// ---------------------------------------------------------------
// IMAGE TAB
// ---------------------------------------------------------------
const imageInput = document.getElementById("imageInput");
const imageDropZone = document.getElementById("imageDropZone");
const runImageBtn = document.getElementById("runImageDetection");
let selectedImageFile = null;

imageDropZone.addEventListener("click", () => imageInput.click());
["dragover", "dragleave", "drop"].forEach((evt) => {
  imageDropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    if (evt === "dragover") imageDropZone.classList.add("dragover");
    if (evt !== "dragover") imageDropZone.classList.remove("dragover");
  });
});
imageDropZone.addEventListener("drop", (e) => {
  if (e.dataTransfer.files.length) {
    selectedImageFile = e.dataTransfer.files[0];
    runImageBtn.disabled = false;
    imageDropZone.querySelector("p").textContent = `Selected: ${selectedImageFile.name}`;
  }
});
imageInput.addEventListener("change", () => {
  if (imageInput.files.length) {
    selectedImageFile = imageInput.files[0];
    runImageBtn.disabled = false;
    imageDropZone.querySelector("p").textContent = `Selected: ${selectedImageFile.name}`;
  }
});

runImageBtn.addEventListener("click", async () => {
  if (!selectedImageFile) return;
  runImageBtn.disabled = true;
  runImageBtn.textContent = "Running detection...";

  const formData = new FormData();
  formData.append("file", selectedImageFile);

  try {
    const res = await fetch("/detect/image", { method: "POST", body: formData });
    const data = await res.json();
    if (data.error) throw new Error(data.error);

    document.getElementById("imageResults").style.display = "block";
    document.getElementById("imageOutput").src = "data:image/jpeg;base64," + data.image_base64;
    document.getElementById("imageDownload").href = data.download_url;
    document.getElementById("imageTotalObjects").textContent = data.total_objects;
    document.getElementById("imageInferenceTime").textContent = data.inference_ms;
    renderCounts(document.getElementById("imageCounts"), data.counts);
    renderDetectionList(document.getElementById("imageDetectionList"), data.detections);
  } catch (err) {
    alert("Detection failed: " + err.message);
  } finally {
    runImageBtn.disabled = false;
    runImageBtn.textContent = "Run Detection";
  }
});

// ---------------------------------------------------------------
// VIDEO TAB
// ---------------------------------------------------------------
const videoInput = document.getElementById("videoInput");
const videoDropZone = document.getElementById("videoDropZone");
const runVideoBtn = document.getElementById("runVideoDetection");
let selectedVideoFile = null;

videoDropZone.addEventListener("click", () => videoInput.click());
videoInput.addEventListener("change", () => {
  if (videoInput.files.length) {
    selectedVideoFile = videoInput.files[0];
    runVideoBtn.disabled = false;
    videoDropZone.querySelector("p").textContent = `Selected: ${selectedVideoFile.name}`;
  }
});

runVideoBtn.addEventListener("click", async () => {
  if (!selectedVideoFile) return;
  runVideoBtn.disabled = true;
  document.getElementById("videoProgress").style.display = "block";

  const formData = new FormData();
  formData.append("file", selectedVideoFile);

  try {
    const res = await fetch("/detect/video", { method: "POST", body: formData });
    const data = await res.json();
    if (data.error) throw new Error(data.error);

    document.getElementById("videoResults").style.display = "block";
    document.getElementById("videoOutput").src = data.download_url;
    document.getElementById("videoDownload").href = data.download_url;
    document.getElementById("videoFramesProcessed").textContent = data.frames_processed;
    document.getElementById("videoTotalFrames").textContent = data.total_frames_in_video;
    document.getElementById("videoProcessingTime").textContent = data.processing_time_s;
    renderCounts(document.getElementById("videoCounts"), data.object_counts);
  } catch (err) {
    alert("Detection failed: " + err.message);
  } finally {
    runVideoBtn.disabled = false;
    document.getElementById("videoProgress").style.display = "none";
  }
});

// ---------------------------------------------------------------
// WEBCAM TAB (live, near real-time)
// ---------------------------------------------------------------
const webcamVideo = document.getElementById("webcamVideo");
const webcamCanvas = document.getElementById("webcamCanvasHidden");
const webcamOutput = document.getElementById("webcamOutput");
const startWebcamBtn = document.getElementById("startWebcam");
const stopWebcamBtn = document.getElementById("stopWebcam");

let webcamStream = null;
let webcamLoopActive = false;

async function startWebcamStream() {
  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({ video: true });
    webcamVideo.srcObject = webcamStream;
    webcamLoopActive = true;
    startWebcamBtn.disabled = true;
    stopWebcamBtn.disabled = false;
    requestAnimationFrame(webcamLoop);
  } catch (err) {
    alert("Could not access webcam: " + err.message);
  }
}

function stopWebcamStream() {
  webcamLoopActive = false;
  if (webcamStream) {
    webcamStream.getTracks().forEach((t) => t.stop());
    webcamStream = null;
  }
  startWebcamBtn.disabled = false;
  stopWebcamBtn.disabled = true;
}

let webcamBusy = false;

async function webcamLoop() {
  if (!webcamLoopActive) return;

  if (!webcamBusy && webcamVideo.videoWidth > 0) {
    webcamBusy = true;
    webcamCanvas.width = webcamVideo.videoWidth;
    webcamCanvas.height = webcamVideo.videoHeight;
    const ctx = webcamCanvas.getContext("2d");
    ctx.drawImage(webcamVideo, 0, 0, webcamCanvas.width, webcamCanvas.height);
    const dataUrl = webcamCanvas.toDataURL("image/jpeg", 0.7);

    try {
      const res = await fetch("/detect/frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: dataUrl }),
      });
      const data = await res.json();
      if (!data.error) {
        webcamOutput.src = "data:image/jpeg;base64," + data.image_base64;
        document.getElementById("webcamTotalObjects").textContent = data.total_objects;
        document.getElementById("webcamInferenceTime").textContent = data.inference_ms;
        renderCounts(document.getElementById("webcamCounts"), data.counts);
      }
    } catch (err) {
      console.error("Frame detection error:", err);
    }
    webcamBusy = false;
  }

  if (webcamLoopActive) requestAnimationFrame(webcamLoop);
}

startWebcamBtn.addEventListener("click", startWebcamStream);
stopWebcamBtn.addEventListener("click", stopWebcamStream);
