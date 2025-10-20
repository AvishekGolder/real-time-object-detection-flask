let currentMode = 'image';
let webcamStream = null;
let detectionChart = null;
let startTime = 0;

document.getElementById('confidenceSlider').addEventListener('input', function() {
    document.getElementById('confidenceValue').textContent = this.value;
});

function setMode(mode) {
    currentMode = mode;
    
    document.getElementById('imageSection').style.display = 'none';
    document.getElementById('webcamSection').style.display = 'none';
    document.getElementById('videoSection').style.display = 'none';
    
    if (mode === 'image') {
        document.getElementById('imageSection').style.display = 'block';
    } else if (mode === 'webcam') {
        document.getElementById('webcamSection').style.display = 'block';
    } else if (mode === 'video') {
        document.getElementById('videoSection').style.display = 'block';
    }
    
    resetDisplay();
}

// Reset display area
function resetDisplay() {
    document.getElementById('placeholder').style.display = 'block';
    document.getElementById('resultImage').style.display = 'none';
    document.getElementById('resultVideo').style.display = 'none';
    document.getElementById('webcam').style.display = 'none';
    document.getElementById('loadingSpinner').classList.add('d-none');
}

// Show loading spinner
function showLoading() {
    document.getElementById('placeholder').style.display = 'none';
    document.getElementById('resultImage').style.display = 'none';
    document.getElementById('resultVideo').style.display = 'none';
    document.getElementById('loadingSpinner').classList.remove('d-none');
    startTime = Date.now();
}

// Hide loading spinner
function hideLoading() {
    document.getElementById('loadingSpinner').classList.add('d-none');
}

// Detect objects in uploaded image
async function detectImage() {
    const imageInput = document.getElementById('imageInput');
    
    if (!imageInput.files || imageInput.files.length === 0) {
        alert('Please select an image first!');
        return;
    }
    
    showLoading();
    
    const formData = new FormData();
    formData.append('image', imageInput.files[0]);
    
    try {
        const response = await fetch('/detect', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.success) {
            displayResults(data);
        } else {
            alert('Error: ' + data.error);
        }
    } catch (error) {
        console.error('Error:', error);
        alert('Failed to process image. Please try again.');
    } finally {
        hideLoading();
    }
}

// Start webcam
async function startWebcam() {
    try {
        const constraints = {
            video: {
                width: { ideal: 1280 },
                height: { ideal: 720 }
            }
        };
        
        webcamStream = await navigator.mediaDevices.getUserMedia(constraints);
        const video = document.getElementById('webcam');
        video.srcObject = webcamStream;
        
        document.getElementById('placeholder').style.display = 'none';
        video.style.display = 'block';
        
        document.getElementById('startWebcam').style.display = 'none';
        document.getElementById('stopWebcam').style.display = 'block';
        document.getElementById('captureBtn').style.display = 'block';
        
    } catch (error) {
        console.error('Error accessing webcam:', error);
        alert('Failed to access webcam. Please ensure permissions are granted.');
    }
}

// Stop webcam
function stopWebcam() {
    if (webcamStream) {
        webcamStream.getTracks().forEach(track => track.stop());
        webcamStream = null;
    }
    
    document.getElementById('webcam').style.display = 'none';
    document.getElementById('startWebcam').style.display = 'block';
    document.getElementById('stopWebcam').style.display = 'none';
    document.getElementById('captureBtn').style.display = 'none';
    resetDisplay();
}

// Capture frame from webcam and detect
async function captureAndDetect() {
    const video = document.getElementById('webcam');
    const canvas = document.getElementById('canvas');
    const context = canvas.getContext('2d');
    

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    

    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    
    const imageData = canvas.toDataURL('image/jpeg', 0.95);
    
    showLoading();
    document.getElementById('webcam').style.display = 'none';
    
    try {
        const response = await fetch('/detect', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ imageData: imageData })
        });
        
        const data = await response.json();
        
        if (data.success) {
            displayResults(data);
            setTimeout(() => {
                document.getElementById('webcam').style.display = 'block';
            }, 500);
        } else {
            alert('Error: ' + data.error);
        }
    } catch (error) {
        console.error('Error:', error);
        alert('Failed to process frame. Please try again.');
    } finally {
        hideLoading();
    }
}

// Detect objects in uploaded video
async function detectVideo() {
    const videoInput = document.getElementById('videoInput');
    
    if (!videoInput.files || videoInput.files.length === 0) {
        alert('Please select a video first!');
        return;
    }
    
    showLoading();
    
    const formData = new FormData();
    formData.append('video', videoInput.files[0]);
    
    try {
        const response = await fetch('/detect-video', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.success) {
            hideLoading();
            
            
            document.getElementById('placeholder').style.display = 'none';
            const resultVideo = document.getElementById('resultVideo');
            resultVideo.src = data.video_url;
            resultVideo.style.display = 'block';
            
            const processingTime = Date.now() - startTime;
            updateStatistics(data.total_detections, Object.keys(data.detection_counts).length, processingTime);
            
            updateDetectionsList(data.detection_counts);
            updateChart(data.detection_counts);
            
        } else {
            alert('Error: ' + data.error);
        }
    } catch (error) {
        console.error('Error:', error);
        alert('Failed to process video. Please try again.');
    } finally {
        hideLoading();
    }
}

// Display detection results
function displayResults(data) {
    hideLoading();
    

    const resultImage = document.getElementById('resultImage');
    resultImage.src = data.annotated_image;
    resultImage.style.display = 'block';
    document.getElementById('placeholder').style.display = 'none';
    
    const processingTime = Date.now() - startTime;
    
    updateStatistics(data.total_objects, Object.keys(data.detection_counts).length, processingTime);
    
    updateDetectionsList(data.detection_counts);
    
    updateChart(data.detection_counts);
}

// Update statistics panel
function updateStatistics(totalObjects, uniqueClasses, processingTime) {
    document.getElementById('totalObjects').textContent = totalObjects;
    document.getElementById('uniqueClasses').textContent = uniqueClasses;
    document.getElementById('processingTime').textContent = processingTime + 'ms';
}

// Update detections list
function updateDetectionsList(detectionCounts) {
    const detectionsList = document.getElementById('detectionsList');
    detectionsList.innerHTML = '';
    
    if (Object.keys(detectionCounts).length === 0) {
        detectionsList.innerHTML = '<p class="text-muted text-center">No objects detected</p>';
        return;
    }
    
    const sortedDetections = Object.entries(detectionCounts).sort((a, b) => b[1] - a[1]);
    
    sortedDetections.forEach(([className, count]) => {
        const detectionItem = document.createElement('div');
        detectionItem.className = 'detection-item';
        
        let badgeColor = 'success';
        if (count >= 10) badgeColor = 'danger';
        else if (count >= 5) badgeColor = 'warning';
        
        detectionItem.innerHTML = `
            <div class="d-flex justify-content-between align-items-center">
                <div>
                    <div class="detection-class">${className}</div>
                    <div class="detection-confidence">Count: ${count}</div>
                </div>
                <span class="badge bg-${badgeColor}">${count}</span>
            </div>
        `;
        
        detectionsList.appendChild(detectionItem);
    });
}

// Update detection chart
function updateChart(detectionCounts) {
    const canvas = document.getElementById('detectionChart');
    const ctx = canvas.getContext('2d');
    
    if (detectionChart) {
        detectionChart.destroy();
    }
    
    if (Object.keys(detectionCounts).length === 0) {
        return;
    }
    
    const labels = Object.keys(detectionCounts);
    const data = Object.values(detectionCounts);
    
    // Generate colors
    const colors = generateColors(labels.length);
    
    detectionChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: data,
                backgroundColor: colors,
                borderWidth: 2,
                borderColor: '#fff'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        boxWidth: 12,
                        font: {
                            size: 11
                        },
                        padding: 10
                    }
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const label = context.label || '';
                            const value = context.parsed || 0;
                            const total = context.dataset.data.reduce((a, b) => a + b, 0);
                            const percentage = ((value / total) * 100).toFixed(1);
                            return `${label}: ${value} (${percentage}%)`;
                        }
                    }
                }
            }
        }
    });
}

// Generate random colors for chart
function generateColors(count) {
    const colors = [
        '#FF6384', '#36A2EB', '#FFCE56', '#4BC0C0', '#9966FF',
        '#FF9F40', '#FF6384', '#C9CBCF', '#4BC0C0', '#FF6384',
        '#36A2EB', '#FFCE56', '#4BC0C0', '#9966FF', '#FF9F40'
    ];
    
    while (colors.length < count) {
        colors.push('#' + Math.floor(Math.random()*16777215).toString(16));
    }
    
    return colors.slice(0, count);
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    console.log('Object Detection Dashboard loaded!');
    
    setMode('image');
});