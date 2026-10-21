let musicList = [];
let videoList = [];
let currentMusicIndex = 0;
let currentVideoIndex = 0;

const audioPlayer = document.getElementById("audioPlayer");
const videoPlayer = document.getElementById("videoPlayer");
const musicUl = document.getElementById("musicList");
const videoUl = document.getElementById("videoList");

// Add Music Files
document.getElementById("musicUpload").addEventListener("change", function (e) {
    [...e.target.files].forEach(file => musicList.push(URL.createObjectURL(file)));
    updateMusicList();
});

// Add Video Files
document.getElementById("videoUpload").addEventListener("change", function (e) {
    [...e.target.files].forEach(file => videoList.push(URL.createObjectURL(file)));
    updateVideoList();
});

// Update Music List UI
function updateMusicList() {
    musicUl.innerHTML = "";
    musicList.forEach((track, index) => {
        const li = document.createElement("li");
        li.textContent = `Track ${index + 1}`;
        li.onclick = () => playMusicFromList(index);
        musicUl.appendChild(li);
    });
}

// Update Video List UI
function updateVideoList() {
    videoUl.innerHTML = "";
    videoList.forEach((vid, index) => {
        const li = document.createElement("li");
        li.textContent = `Video ${index + 1}`;
        li.onclick = () => playVideoFromList(index);
        videoUl.appendChild(li);
    });
}

/*-------------------------
   MUSIC PLAYER FUNCTIONS
-------------------------*/
function playMusicFromList(index) {
    stopVideo();  // Stop video when music starts
    currentMusicIndex = index;
    audioPlayer.src = musicList[index];
    audioPlayer.play();
}

function playMusic() {
    stopVideo();
    audioPlayer.play();
}

function pauseMusic() { audioPlayer.pause(); }

function nextMusic() {
    if (currentMusicIndex < musicList.length - 1) currentMusicIndex++;
    playMusicFromList(currentMusicIndex);
}

function prevMusic() {
    if (currentMusicIndex > 0) currentMusicIndex--;
    playMusicFromList(currentMusicIndex);
}

function skipMusic(sec) { audioPlayer.currentTime += sec; }


/*-------------------------
   VIDEO PLAYER FUNCTIONS
-------------------------*/
function playVideoFromList(index) {
    stopMusic(); // Stop music when video starts
    currentVideoIndex = index;
    videoPlayer.src = videoList[index];
    videoPlayer.play();
}

function playVideo() {
    stopMusic();
    videoPlayer.play();
}

function pauseVideo() { videoPlayer.pause(); }

function nextVideo() {
    if (currentVideoIndex < videoList.length - 1) currentVideoIndex++;
    playVideoFromList(currentVideoIndex);
}

function prevVideo() {
    if (currentVideoIndex > 0) currentVideoIndex--;
    playVideoFromList(currentVideoIndex);
}

function skipVideo(sec) { videoPlayer.currentTime += sec; }

/*-------------------------
   STOP FUNCTIONS
-------------------------*/
function stopMusic() {
    audioPlayer.pause();
    audioPlayer.currentTime = 0;
}

function stopVideo() {
    videoPlayer.pause();
    videoPlayer.currentTime = 0;
}
