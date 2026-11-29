/* ==========================================
   DOM ELEMENTS
========================================== */

const chat = document.getElementById("chat");
const form = document.getElementById("chatForm");
const input = document.getElementById("message");

const sendBtn = document.getElementById("sendBtn");
const stopBtn = document.getElementById("stopBtn");

const micBtn = document.getElementById("micBtn");
const stopMicBtn = document.getElementById("stopMicBtn");
const cancelMicBtn = document.getElementById("cancelMicBtn");
const waveform = document.getElementById("waveform");
const voiceStatus = document.getElementById("voiceStatus");

const welcome = document.getElementById("welcome");
const themeBtn = document.getElementById("themeBtn");

const matchModal = document.getElementById("matchModal");
const openMatchBtn = document.getElementById("openMatchBtn");
const closeMatchBtn = document.getElementById("closeMatchBtn");

const jdFile = document.getElementById("jdFile");
const fileName = document.getElementById("fileName");

const uploadTab = document.getElementById("uploadTab");
const pasteTab = document.getElementById("pasteTab");
const uploadPanel = document.getElementById("uploadPanel");
const pastePanel = document.getElementById("pastePanel");

const jdText = document.getElementById("jdText");
const jdCharCount = document.getElementById("jdCharCount");

const matchBtn = document.getElementById("matchBtn");
const matchResult = document.getElementById("matchResult");

const API_URL = "";


/* ==========================================
   APPLICATION STATE
========================================== */

let conversationHistory = [];
let controller = null;
let activeAssistantMessage = null;

let recognition = null;
let isRecording = false;
let pendingSendAfterRecording = false;
let voiceTranscript = "";

let jdInputMode = "upload";


/* ==========================================
   MARKDOWN RENDERING
========================================== */

function escapeHTML(value) {
    return String(value ?? "").replace(/[&<>"']/g, char => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    })[char]);
}


function renderAssistantContent(content) {
    if (!content) return "";

    // Safe fallback if CDN libraries are unavailable.
    if (
        typeof marked === "undefined" ||
        typeof DOMPurify === "undefined"
    ) {
        return escapeHTML(content).replace(/\n/g, "<br>");
    }

    const html = marked.parse(content, {
        breaks: true,
        gfm: true
    });

    return DOMPurify.sanitize(html);
}


/* ==========================================
   ADD MESSAGE TO CHAT
========================================== */

function addMessage(role, content = "") {
    const message = document.createElement("div");

    message.className = `message ${role}`;

    if (role === "assistant") {
        message.innerHTML = renderAssistantContent(content);
    } else {
        message.textContent = content;
    }

    chat.appendChild(message);

    message.scrollIntoView({
        behavior: "smooth",
        block: "end"
    });

    return message;
}


/* ==========================================
   SSE EVENT PROCESSING
========================================== */

function processSSEEvent(eventText, onToken) {
    if (!eventText.trim()) return;

    const lines = eventText.split("\n");

    const dataLines = lines
        .filter(line => line.startsWith("data:"))
        .map(line => line.slice(5).trimStart());

    if (!dataLines.length) return;

    const payload = dataLines.join("\n");

    if (payload === "[DONE]") return;

    try {
        const data = JSON.parse(payload);

        if (data.error) {
            throw new Error(data.error);
        }

        if (data.token) {
            onToken(data.token);
        }

    } catch (error) {
        if (error instanceof SyntaxError) {
            throw new Error(
                "Unable to read the server's streaming response."
            );
        }

        throw error;
    }
}


/* ==========================================
   SEND MESSAGE TO AI
========================================== */

async function sendMessage(messageText) {
    const message = messageText.trim();

    if (!message || controller) return;

    welcome.hidden = true;

    addMessage("user", message);

    input.value = "";
    resizeInput();

    sendBtn.disabled = true;

    stopBtn.hidden = false;
    stopBtn.disabled = false;

    controller = new AbortController();

    activeAssistantMessage = addMessage(
        "assistant",
        "Thinking..."
    );

    let answer = "";
    let streamingTextNode = null;

    try {
        const response = await fetch(`${API_URL}/api/chat`, {
            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                message,
                history: conversationHistory
            }),

            signal: controller.signal
        });

        if (!response.ok) {
            let errorMessage = "Request failed";

            try {
                const errorData = await response.json();

                errorMessage =
                    errorData.detail || errorMessage;

            } catch (_) {}

            throw new Error(errorMessage);
        }

        if (!response.body) {
            throw new Error(
                "Streaming response is not supported."
            );
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();

        let buffer = "";

        // Remove the initial Thinking message.
        activeAssistantMessage.textContent = "";

        // Create one text node and append tokens to it.
        // This avoids rebuilding the complete message each time.
        streamingTextNode = document.createTextNode("");

        activeAssistantMessage.appendChild(
            streamingTextNode
        );

        function handleToken(token) {
            answer += token;

            // Append only the new token.
            streamingTextNode.appendData(token);
        }

        while (true) {
            const { value, done } = await reader.read();

            if (done) break;

            buffer += decoder.decode(value, {
                stream: true
            });

            // Support both LF and CRLF SSE formatting.
            buffer = buffer.replace(/\r\n/g, "\n");

            const events = buffer.split("\n\n");

            buffer = events.pop();

            for (const event of events) {
                processSSEEvent(event, handleToken);
            }
        }

        // Process any remaining decoder bytes.
        buffer += decoder.decode();

        buffer = buffer.replace(/\r\n/g, "\n");

        // Process a final event even if the server omitted
        // the usual final blank line.
        if (buffer.trim()) {
            processSSEEvent(buffer, handleToken);
        }

        if (answer) {
            // Markdown is parsed only once after streaming.
            activeAssistantMessage.innerHTML =
                renderAssistantContent(answer);

            // Save the conversation for follow-up questions.
            conversationHistory.push(
                {
                    role: "user",
                    content: message
                },
                {
                    role: "assistant",
                    content: answer
                }
            );

            // Keep recent conversation context manageable.
            conversationHistory =
                conversationHistory.slice(-8);

            activeAssistantMessage.scrollIntoView({
                behavior: "smooth",
                block: "end"
            });

        } else {
            activeAssistantMessage.textContent =
                "No response received. Please try again.";
        }

    } catch (error) {
        if (error.name === "AbortError") {
            if (activeAssistantMessage) {
                if (answer) {
                    activeAssistantMessage.innerHTML =
                        renderAssistantContent(answer);

                    const stopNotice =
                        document.createElement("p");

                    stopNotice.className = "generation-stopped";
                    stopNotice.textContent =
                        "Generation stopped.";

                    activeAssistantMessage.appendChild(
                        stopNotice
                    );

                } else {
                    activeAssistantMessage.textContent =
                        "Generation stopped.";
                }
            }

        } else {
            if (activeAssistantMessage) {
                activeAssistantMessage.classList.add("error");

                activeAssistantMessage.textContent =
                    `Unable to get an answer: ${error.message}`;
            }
        }

    } finally {
        controller = null;
        activeAssistantMessage = null;

        sendBtn.disabled = false;

        stopBtn.hidden = true;
        stopBtn.disabled = true;

        input.focus();
    }
}


/* ==========================================
   TEXTAREA AUTO RESIZE
========================================== */

function resizeInput() {
    input.style.height = "auto";

    input.style.height =
        `${Math.min(input.scrollHeight, 180)}px`;
}

input.addEventListener("input", resizeInput);


/* ==========================================
   VOICE INPUT UI
========================================== */

function setRecordingUI(active) {
    isRecording = active;

    micBtn.hidden = active;
    waveform.hidden = !active;

    stopMicBtn.hidden = !active;
    cancelMicBtn.hidden = !active;

    voiceStatus.hidden = !active;

    voiceStatus.textContent =
        active ? "Listening" : "";

    input.placeholder = active
        ? "Listening..."
        : "Message Aman's AI...";
}


/* ==========================================
   START MICROPHONE
========================================== */

function startMicrophone() {
    const SpeechRecognition =
        window.SpeechRecognition ||
        window.webkitSpeechRecognition;

    if (!SpeechRecognition) {
        voiceStatus.hidden = false;

        voiceStatus.textContent =
            "Voice input requires Chrome or Edge.";

        return;
    }

    if (controller) {
        voiceStatus.hidden = false;

        voiceStatus.textContent =
            "Wait for the current AI response to finish.";

        return;
    }

    if (isRecording) return;

    recognition = new SpeechRecognition();

    recognition.lang = "en-IN";
    recognition.continuous = true;
    recognition.interimResults = true;

    voiceTranscript = "";
    pendingSendAfterRecording = false;

    recognition.onstart = function () {
        input.value = "";

        resizeInput();

        setRecordingUI(true);
    };

    recognition.onresult = function (event) {
        let finalText = "";
        let interimText = "";

        for (
            let i = event.resultIndex;
            i < event.results.length;
            i++
        ) {
            const transcript =
                event.results[i][0].transcript;

            if (event.results[i].isFinal) {
                finalText += transcript + " ";
            } else {
                interimText += transcript;
            }
        }

        if (finalText) {
            voiceTranscript += finalText;
        }

        input.value =
            voiceTranscript + interimText;

        resizeInput();
    };

    recognition.onerror = function (event) {
        if (event.error !== "aborted") {
            voiceStatus.hidden = false;

            voiceStatus.textContent =
                `Microphone error: ${event.error}`;
        }
    };

    recognition.onend = function () {
        const shouldSend =
            pendingSendAfterRecording;

        pendingSendAfterRecording = false;

        setRecordingUI(false);

        recognition = null;

        resizeInput();

        if (shouldSend) {
            const spokenMessage =
                input.value.trim();

            if (spokenMessage) {
                sendMessage(spokenMessage);
            } else {
                voiceStatus.hidden = false;

                voiceStatus.textContent =
                    "No speech detected. Try again.";
            }
        }
    };

    try {
        recognition.start();

    } catch (error) {
        recognition = null;

        setRecordingUI(false);

        voiceStatus.hidden = false;

        voiceStatus.textContent =
            "Unable to start microphone. Try again.";
    }
}


/* ==========================================
   STOP RECORDING - KEEP TRANSCRIPT
========================================== */

function stopMicrophone() {
    if (!recognition || !isRecording) return;

    pendingSendAfterRecording = false;

    recognition.stop();
}


/* ==========================================
   CANCEL RECORDING AND CLEAR TRANSCRIPT
========================================== */

function cancelMicrophone() {
    if (!recognition) return;

    pendingSendAfterRecording = false;

    const currentRecognition = recognition;

    recognition = null;

    currentRecognition.onend = null;
    currentRecognition.onerror = null;
    currentRecognition.onresult = null;

    try {
        currentRecognition.abort();
    } catch (_) {}

    setRecordingUI(false);

    input.value = "";

    resizeInput();

    input.focus();
}


/* ==========================================
   MICROPHONE BUTTONS
========================================== */

micBtn.addEventListener(
    "click",
    startMicrophone
);

stopMicBtn.addEventListener(
    "click",
    stopMicrophone
);

cancelMicBtn.addEventListener(
    "click",
    cancelMicrophone
);


/* ==========================================
   FORM SUBMISSION
========================================== */

form.addEventListener("submit", function (event) {
    event.preventDefault();

    if (isRecording && recognition) {
        // Stop recording and send the recognized transcript.
        pendingSendAfterRecording = true;

        recognition.stop();

        return;
    }

    sendMessage(input.value);
});


/* ==========================================
   ENTER TO SEND
========================================== */

input.addEventListener("keydown", function (event) {
    if (
        event.key === "Enter" &&
        !event.shiftKey &&
        !event.isComposing
    ) {
        event.preventDefault();

        form.requestSubmit();
    }
});


/* ==========================================
   STOP AI GENERATION
========================================== */

stopBtn.addEventListener("click", function () {
    if (controller) {
        controller.abort();
    }
});


/* ==========================================
   SUGGESTED QUESTIONS
========================================== */

document.querySelectorAll(".suggestion").forEach(button => {
    button.addEventListener("click", function () {
        sendMessage(button.textContent);
    });
});


/* ==========================================
   LIGHT / DARK THEME
========================================== */

function applyTheme(theme) {
    document.body.classList.toggle(
        "dark",
        theme === "dark"
    );

    themeBtn.textContent =
        theme === "dark" ? "☀" : "◐";

    themeBtn.title =
        theme === "dark"
            ? "Switch to light mode"
            : "Switch to dark mode";
}

let savedTheme = "light";

try {
    savedTheme =
        localStorage.getItem("aman-ai-theme") || "light";

} catch (_) {}

applyTheme(savedTheme);

themeBtn.addEventListener("click", function () {
    const nextTheme =
        document.body.classList.contains("dark")
            ? "light"
            : "dark";

    applyTheme(nextTheme);

    try {
        localStorage.setItem(
            "aman-ai-theme",
            nextTheme
        );
    } catch (_) {}
});


/* ==========================================
   JOB DESCRIPTION MODAL
========================================== */

function openMatchModal() {
    matchModal.hidden = false;

    document.body.style.overflow = "hidden";

    closeMatchBtn.focus();
}

function closeMatchModal() {
    matchModal.hidden = true;

    document.body.style.overflow = "";

    openMatchBtn.focus();
}

openMatchBtn.addEventListener(
    "click",
    openMatchModal
);

closeMatchBtn.addEventListener(
    "click",
    closeMatchModal
);

matchModal.addEventListener("click", function (event) {
    if (event.target === matchModal) {
        closeMatchModal();
    }
});

document.addEventListener("keydown", function (event) {
    if (
        event.key === "Escape" &&
        !matchModal.hidden
    ) {
        closeMatchModal();
    }
});


/* ==========================================
   JOB DESCRIPTION INPUT MODE
========================================== */

function setJDInputMode(mode) {
    jdInputMode = mode;

    const uploadActive = mode === "upload";

    uploadTab.classList.toggle("active", uploadActive);
    pasteTab.classList.toggle("active", !uploadActive);

    uploadTab.setAttribute(
        "aria-selected",
        String(uploadActive)
    );

    pasteTab.setAttribute(
        "aria-selected",
        String(!uploadActive)
    );

    uploadPanel.hidden = !uploadActive;
    pastePanel.hidden = uploadActive;

    matchResult.innerHTML = "";
}


uploadTab.addEventListener("click", function () {
    setJDInputMode("upload");
});


pasteTab.addEventListener("click", function () {
    setJDInputMode("paste");
});


/* ==========================================
   PASTED TEXT CHARACTER COUNTER
========================================== */

jdText.addEventListener("input", function () {
    jdCharCount.textContent =
        `${jdText.value.length.toLocaleString()} / 10,000`;

    matchResult.innerHTML = "";
});


/* ==========================================
   SELECTED JOB DESCRIPTION FILE
========================================== */

jdFile.addEventListener("change", function () {
    const file = jdFile.files[0];

    fileName.textContent = file
        ? file.name
        : "Choose a job description file";

    matchResult.innerHTML = "";
});


/* ==========================================
   CREATE RESULT LIST
========================================== */

function createResultList(title, items) {
    const listItems = (items || [])
        .map(item => `<li>${escapeHTML(item)}</li>`)
        .join("");

    return `
        <section>
            <h4>${escapeHTML(title)}</h4>
            <ul>
                ${listItems || "<li>None specified</li>"}
            </ul>
        </section>
    `;
}


/* ==========================================
   ANALYSE JOB DESCRIPTION
========================================== */

matchBtn.addEventListener("click", async function () {

    const file = jdFile.files[0];
    const pastedText = jdText.value.trim();


    // Validate selected input method.
    if (jdInputMode === "upload") {

        if (!file) {
            matchResult.textContent =
                "Please upload a job description first.";

            return;
        }

        if (!/\.(pdf|docx|txt)$/i.test(file.name)) {
            matchResult.textContent =
                "Please upload a PDF, DOCX, or TXT file.";

            return;
        }

    } else {

        if (!pastedText) {
            matchResult.textContent =
                "Please paste a job description first.";

            return;
        }

        if (pastedText.length > 10000) {
            matchResult.textContent =
                "Job description must not exceed 10,000 characters.";

            return;
        }
    }


    // Loading state.
    matchBtn.disabled = true;

    matchBtn.textContent =
        "Analysing your match...";

    matchResult.textContent =
        "Comparing job requirements with candidate experience...";


    try {

        const body = new FormData();


        // Send either file or pasted text.
        if (jdInputMode === "upload") {

            body.append("file", file);

        } else {

            body.append("jd_text", pastedText);
        }


        const response = await fetch(
            `${API_URL}/api/match`,
            {
                method: "POST",
                body
            }
        );


        let data;

        try {

            data = await response.json();

        } catch (_) {

            throw new Error(
                "The server returned an invalid response."
            );
        }


        if (!response.ok) {

            throw new Error(
                data.detail || "Matching failed"
            );
        }


        // Display matching results.
        matchResult.innerHTML = `

            <div class="score">
                ${escapeHTML(data.match_percentage)}% alignment
            </div>

            <p>
                ${escapeHTML(data.overall_assessment || "")}
            </p>

            <div class="result-grid">

                ${createResultList(
                    "Strong matches",
                    data.strong_matches
                )}

                ${createResultList(
                    "Partial matches",
                    data.partial_matches
                )}

                ${createResultList(
                    "Gaps",
                    data.gaps
                )}

                ${createResultList(
                    "Questions to verify",
                    data.questions_to_verify
                )}

            </div>

            <p>
                <strong>Assessment:</strong>
                ${escapeHTML(data.recommendation || "")}
            </p>

            <small>
                AI-generated estimate, not a hiring decision.
            </small>

        `;


    } catch (error) {

        matchResult.textContent =
            `Unable to analyse: ${error.message}`;

    } finally {

        matchBtn.disabled = false;

        matchBtn.innerHTML =
            'Analyse job match <span>→</span>';
    }

});


/* ==========================================
   INITIALIZATION
========================================== */

console.log("Aman's AI Assistant initialized.");