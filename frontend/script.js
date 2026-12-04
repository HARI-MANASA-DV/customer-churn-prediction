
const API_URL = "https://customer-churn-prediction-vf9a.onrender.com/predict";

const form = document.getElementById("churnForm");
const resultDiv = document.getElementById("result");
const submitButton = form.querySelector("button[type='submit']");

form.addEventListener("submit", async function (event) {
    event.preventDefault();

    const customerData = {
        gender: document.getElementById("gender").value,
        SeniorCitizen: Number(document.getElementById("SeniorCitizen").value),
        Partner: document.getElementById("Partner").value,
        Dependents: document.getElementById("Dependents").value,
        tenure: Number(document.getElementById("tenure").value),
        PhoneService: document.getElementById("PhoneService").value,
        MultipleLines: document.getElementById("MultipleLines").value,
        InternetService: document.getElementById("InternetService").value,
        OnlineSecurity: document.getElementById("OnlineSecurity").value,
        OnlineBackup: document.getElementById("OnlineBackup").value,
        DeviceProtection: document.getElementById("DeviceProtection").value,
        TechSupport: document.getElementById("TechSupport").value,
        StreamingTV: document.getElementById("StreamingTV").value,
        StreamingMovies: document.getElementById("StreamingMovies").value,
        Contract: document.getElementById("Contract").value,
        PaperlessBilling: document.getElementById("PaperlessBilling").value,
        PaymentMethod: document.getElementById("PaymentMethod").value,
        MonthlyCharges: Number(document.getElementById("MonthlyCharges").value),
        TotalCharges: Number(document.getElementById("TotalCharges").value)
    };

    resultDiv.innerHTML = "";
    submitButton.disabled = true;
    submitButton.textContent = "Predicting...";

    const loadingMessage = document.createElement("p");
    loadingMessage.textContent = "Analyzing customer information...";
    resultDiv.appendChild(loadingMessage);

    try {
        const response = await fetch(API_URL, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(customerData)
        });

        if (!response.ok) {
            throw new Error(`API Error: ${response.status}`);
        }

        const data = await response.json();

        const isChurn = data.churn_prediction === 1;
        const probability = data.churn_probability * 100;
        const threshold = data.decision_threshold * 100;

        resultDiv.innerHTML = `
            <div class="result-card ${isChurn ? "churn" : "no-churn"}">

                <h3>
                    ${isChurn
                        ? "⚠️ Customer Likely to Churn"
                        : "✅ Customer Likely to Stay"}
                </h3>

                <p>Churn Probability</p>

                <div class="probability">
                    ${probability.toFixed(2)}%
                </div>

                <div class="progress-container">
                    <div class="progress-bar"
                         style="width: ${probability}%">
                    </div>
                </div>

                <div class="result-details">
                    <p><strong>Prediction:</strong> ${data.churn_result}</p>
                    <p><strong>Decision Threshold:</strong> ${threshold.toFixed(2)}%</p>
                </div>

            </div>
        `;

    } catch (error) {
        console.error("Prediction error:", error);

        resultDiv.innerHTML = `
            <div class="error-message">
                <strong>Prediction Failed!</strong>
                <p>Unable to connect to the prediction API.
                Please try again.</p>
            </div>
        `;

    } finally {
        submitButton.disabled = false;
        submitButton.textContent = "Predict Churn";
    }
});
