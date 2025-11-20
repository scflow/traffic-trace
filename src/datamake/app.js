const canvas = document.getElementById('drawing-canvas');
const ctx = canvas.getContext('2d');

const straightBtn = document.getElementById('straight-btn');
const leftTurnBtn = document.getElementById('left-turn-btn');
const rightTurnBtn = document.getElementById('right-turn-btn');
const clearBtn = document.getElementById('clear-btn');
let isDrawing = false;
let currentTrajectory = [];

ctx.lineWidth = 3;
ctx.lineCap = 'round';
ctx.strokeStyle = '#000';

function resizeCanvas() {
    const container = document.querySelector('.drawing-area');
    canvas.width = container.offsetWidth;
    canvas.height = container.offsetWidth * 0.75; // Maintain 4:3 aspect ratio
    ctx.lineWidth = 3;
    ctx.lineCap = 'round';
    ctx.strokeStyle = '#000';
}

window.addEventListener('load', resizeCanvas);
window.addEventListener('resize', resizeCanvas);

function startDrawing(e) {
    e.preventDefault();
    isDrawing = true;
    clearCanvas(); // Clear canvas for new drawing
    const [x, y] = getPos(e);
    ctx.beginPath();
    ctx.moveTo(x, y);
    currentTrajectory.push([x, y]);
}

function draw(e) {
    e.preventDefault();
    if (!isDrawing) return;
    const [x, y] = getPos(e);
    ctx.lineTo(x, y);
    ctx.stroke();
    currentTrajectory.push([x, y]);
}

function stopDrawing() {
    if (!isDrawing) return;
    isDrawing = false;
    if (currentTrajectory.length > 1) {
        const end = currentTrajectory[currentTrajectory.length - 1];
        let start = currentTrajectory[0]; // Default to the first point

        // Find a suitable start point for a stable arrow direction
        const minDistance = 10; // Minimum distance for a stable direction
        for (let i = currentTrajectory.length - 2; i >= 0; i--) {
            const point = currentTrajectory[i];
            const distance = Math.sqrt(Math.pow(end[0] - point[0], 2) + Math.pow(end[1] - point[1], 2));
            if (distance >= minDistance) {
                start = point;
                break;
            }
        }

        // If no suitable point is found (short trajectory), use the second to last point if available
        if (start === currentTrajectory[0] && currentTrajectory.length > 1) {
            start = currentTrajectory[currentTrajectory.length - 2];
        }

        drawArrowhead(start[0], start[1], end[0], end[1]);
    }
}

function drawArrowhead(fromX, fromY, toX, toY) {
    const headlen = 15; // length of head in pixels
    const dx = toX - fromX;
    const dy = toY - fromY;
    const angle = Math.atan2(dy, dx);
    ctx.save();
    ctx.strokeStyle = '#f00'; // Arrow color
    ctx.fillStyle = '#f00';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(toX, toY);
    ctx.lineTo(toX - headlen * Math.cos(angle - Math.PI / 6), toY - headlen * Math.sin(angle - Math.PI / 6));
    ctx.lineTo(toX - headlen * Math.cos(angle + Math.PI / 6), toY - headlen * Math.sin(angle + Math.PI / 6));
    ctx.closePath();
    ctx.stroke();
    ctx.fill();
    ctx.restore();
}

function getPos(e) {
    const rect = canvas.getBoundingClientRect();
    if (e.touches && e.touches.length > 0) {
        return [e.touches[0].clientX - rect.left, e.touches[0].clientY - rect.top];
    }
    return [e.clientX - rect.left, e.clientY - rect.top];
}

function clearCanvas() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    currentTrajectory = [];
}

function saveTrajectory(type) {
    if (currentTrajectory.length < 2) {
        alert('Please draw a trajectory first.');
        return;
    }
    const data = { type: type, points: currentTrajectory };

    fetch('/save_trajectory', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify(data),
    })
    .then(response => response.json())
    .then(result => {
        console.log('Success:', result);

        clearCanvas(); // Clear after successful save
    })
    .catch(error => {
        console.error('Error:', error);
        alert('Failed to save trajectory.');
    });
}

canvas.addEventListener('mousedown', startDrawing);
canvas.addEventListener('mousemove', draw);
canvas.addEventListener('mouseup', stopDrawing);
canvas.addEventListener('mouseout', stopDrawing);

canvas.addEventListener('touchstart', startDrawing);
canvas.addEventListener('touchmove', draw);
canvas.addEventListener('touchend', stopDrawing);

straightBtn.addEventListener('click', () => saveTrajectory('straight'));
leftTurnBtn.addEventListener('click', () => saveTrajectory('left_turn'));
rightTurnBtn.addEventListener('click', () => saveTrajectory('right_turn'));
clearBtn.addEventListener('click', clearCanvas);