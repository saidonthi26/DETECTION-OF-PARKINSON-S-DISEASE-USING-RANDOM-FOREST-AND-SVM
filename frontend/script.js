// script.js

const form = document.getElementById("uploadForm");
const preview = document.getElementById("preview");
const resultDiv = document.getElementById("result");

// Show preview when a file is selected
document.getElementById("fileInput").addEventListener("change", function () {
  const file = this.files[0];
  if (file) {
    const reader = new FileReader();
    reader.onload = function (e) {
      preview.innerHTML = `<img src="${e.target.result}" alt="Preview Image" style="max-width: 300px;">`;
    };
    reader.readAsDataURL(file);
  } else {
    preview.innerHTML = "";
  }
});

// Handle form submission
form.addEventListener("submit", async function (e) {
  e.preventDefault();

  const file = document.getElementById("fileInput").files[0];
  const model = document.getElementById("modelSelect").value;
  const user = document.getElementById("userName").value || "Guest";

  if (!file) {
    alert("Please upload an image first!");
    return;
  }

  resultDiv.innerHTML = "⏳ Processing...";

  const formData = new FormData();
  formData.append("file", file);
  formData.append("model_name", model);
  formData.append("user_name", user);

  try {
    const res = await fetch("http://127.0.0.1:8000/predict/", {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      throw new Error(`Server error: ${res.status}`);
    }

    const data = await res.json();

    if (data.error) {
      resultDiv.innerHTML = `❌ Error: ${data.error}`;
      return;
    }

    const colorClass =
      data.prediction.toLowerCase() === "healthy"
        ? "result-healthy"
        : "result-parkinson";

    resultDiv.innerHTML = `
      🧩 Prediction: <span class="${colorClass}">${data.prediction}</span><br>
      🧠 Model Used: ${data.model}<br>
      👤 User: ${data.user}<br>
      📊 Accuracy: ${data.accuracy}%
    `;
  } catch (error) {
    console.error("Fetch error:", error);
    resultDiv.innerHTML = "❌ Error connecting to backend.";
  }
});
