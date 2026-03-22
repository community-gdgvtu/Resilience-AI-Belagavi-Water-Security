# Resilience AI: Belagavi Water Security

This project is a multi-agent AI system for drought prediction and municipal advisory, focusing on the water security of Belagavi. It was built at GDG on Campus, VTU Belagavi.

## 🌊 Overview

Resilience AI uses a combination of Google Cloud services to provide a comprehensive water security solution:

*   **BigQuery ML:** A time-series model is used to forecast water levels for the next 60 days.
*   **Vertex AI Gemini:** A multi-agent system, with each agent powered by a Gemini model, analyzes the forecast and generates reports:
    *   **Data Analyst Agent:** Reviews the forecast data and generates a report on the water level trends.
    *   **Policy Maker Agent:** Drafts a municipal protocol based on the analyst's report.
    *   **PR Director Agent:** Creates a public advisory and social media drafts based on the municipal protocol.
*   **Google Translate API:** Translates the public advisory into Kannada.
*   **Google Text-to-Speech API:** Generates an audio broadcast of the advisory in Kannada.
*   **Streamlit:** A web application provides an interactive interface to configure and run the multi-agent system.

## ⚙️ Project Structure

```
.
├── agents.json
├── app.py
├── Dockerfile
├── generate_data.py
├── header.png
└── requirements.txt
```

*   `app.py`: The main Streamlit application.
*   `generate_data.py`: A script to generate sample data for the BigQuery ML model.
*   `agents.json`: Configuration file for the different AI agents.
*   `Dockerfile`: Dockerfile for containerizing the application.
*   `header.png`: Header image for the Streamlit app.
*   `requirements.txt`: Python dependencies.

## 🚀 Getting Started

### Prerequisites

*   A Google Cloud project with the following APIs enabled:
    *   BigQuery API
    *   Vertex AI API
    *   Translate API
    *   Text-to-Speech API
*   `gcloud` CLI authenticated to your Google Cloud project.
*   Python 3.9+

### Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/your-username/vtu-resilience-ai.git
    cd vtu-resilience-ai
    ```
2.  Install the dependencies:
    ```bash
    pip install -r requirements.txt
    ```

### Data Generation

1.  Run the `generate_data.py` script to create a BigQuery dataset and table with sample data:
    ```bash
    python generate_data.py
    ```

### Running the Application

1.  Run the Streamlit app:
    ```bash
    streamlit run app.py
    ```
2.  Open your browser to `http://localhost:8501`.

### Docker

You can also run the application in a Docker container:

1.  Build the Docker image:
    ```bash
    docker build -t vtu-resilience-ai .
    ```
2.  Run the Docker container:
    ```bash
    docker run -p 8080:8080 -e GOOGLE_CLOUD_PROJECT=<your-gcp-project-id> vtu-resilience-ai
    ```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a pull request.

## 📝 License

This project is licensed under the Apache 2.0 License. See the `LICENSE` file for details.
