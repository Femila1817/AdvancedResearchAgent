# 🏥 MediSyn Labs - Healthcare Research Assistant

## 🔍 Overview

The **Healthcare Research Assistant** is an AI-powered system built with **AutoGen** and **Google Gemini 1.5 Flash** specifically designed for medical researchers, healthcare analysts, and clinicians. It streamlines the process of reviewing medical literature, summarizing findings, and comparing therapies across diseases and populations through an intelligent natural language interface.

---

## 📋 Problem Statement

Medical professionals at MediSyn Labs face significant challenges in their research workflow:

- **Time-Consuming Manual Review**: Excessive hours spent manually reviewing vast amounts of medical literature
- **Inefficient Data Synthesis**: Labor-intensive process of summarizing findings and comparing therapies
- **Research Bottleneck**: Manual effort creates significant bottlenecks, impeding research efficiency
- **Human Error Susceptibility**: Current methods are prone to human error, impacting research accuracy
- **Limited Analysis Scope**: Time constraints restrict the depth and scope of analysis
- **Delayed Medical Advancement**: These limitations delay medical understanding and innovation

---

## 🎯 Solution

Our Healthcare Research Assistant addresses these challenges by providing:

- **Intelligent Research Agent**: Specialized AI agents for different types of medical research
- **Flexible Query-Response System**: Supports summarization, session memory, and query comparison
- **Human-in-the-Loop (HITL)**: Critical summaries and subtopic generation with human approval
- **Persistent Memory Management**: Short-term and long-term memory for research continuity
- **State Management**: Advanced workflow orchestration with LangGraph
- **Interactive UI**: Streamlit-based interface for real-time researcher interaction

---

## 🧩 Architecture

### Core Components

1. **Healthcare Memory System** (`healthcare_memory.py`)
   - AgentState with short-term and long-term memory
   - SQLite-based persistent storage
   - Query and response management

2. **Specialized Agents** (`healthcare_agents.py`)
   - Literature Review Agent
   - Treatment Comparison Agent
   - Clinical Question Agent
   - User Proxy Agent

3. **State Management** (`state_graph.py`)
   - LangGraph-based workflow orchestration
   - State transitions and memory updates
   - Quality checks and human review integration

4. **Streamlit UI** (`healthcare_streamlit_app.py`)
   - Healthcare-specific interface
   - HITL approval workflows
   - Analytics and reporting

---

## 🛠️ Features

### Core Functionality
- 🧠 **Gemini-Powered Analysis**: Advanced medical literature review and analysis
- 📑 **Automatic Topic Decomposition**: Break down complex medical topics into subtopics
- ✍️ **Editable Summaries**: Human-in-the-loop approval workflow for critical content
- ⏭️ **Step-by-Step Navigation**: Guided research workflow with state management
- 📥 **Multi-Format Export**: Download reports in Word, CSV, and PDF formats
- 🖥️ **Intuitive Interface**: Healthcare-focused Streamlit UI

### Advanced Features
- 🔄 **Session Memory**: Maintain context across research sessions
- 👨‍⚕️ **Human Approval**: Critical medical content requires human review
- 📊 **Analytics Dashboard**: Research statistics and performance metrics
- 🗄️ **Persistent Storage**: Long-term memory across research projects
- 🎯 **Disease-Specific Focus**: Targeted research by medical specialty
- 📈 **Quality Scoring**: Confidence and quality assessment for all responses

---

## 🧠 Tech Stack

- **Google Gemini 1.5 Flash** – Core language model for medical analysis
- **AutoGen** – Multi-agent orchestration and conversation management
- **LangGraph** – State management and workflow orchestration
- **Streamlit** – Interactive web interface
- **SQLite** – Persistent memory storage
- **Pydantic** – Data validation and schema management
- **Plotly** – Interactive analytics and visualization
- **Python** – Core application logic

---

## 📦 Project Structure

```
AdvancedResearchAgent/
├── healthcare_memory.py          # Memory management and data models
├── healthcare_agents.py          # Specialized healthcare research agents
├── state_graph.py               # State management and workflow orchestration
├── healthcare_streamlit_app.py  # Main Streamlit application
├── model_config.json           # Gemini API configuration
├── requirements.txt            # Python dependencies
├── README.md                  # Project documentation
└── healthcare_memory.db       # SQLite database (created automatically)
```

---

## ⚙️ Setup Instructions

### 1. Prerequisites

- Python 3.8 or higher
- Google Gemini API key
- Git (for cloning)

### 2. Clone the Repository

```bash
git clone <repository-url>
cd AdvancedResearchAgent
```

### 3. Create and Activate Virtual Environment

```bash
# Create virtual environment
python -m venv new_venv

# Activate virtual environment
# On Windows:
new_venv\Scripts\activate
# On macOS/Linux:
source new_venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure API Keys

Ensure your `model_config.json` contains your Google Gemini API key:

```json
[
  {
    "model": "gemini-1.5-flash",
    "api_key": "your_google_api_key_here",
    "api_type": "google"
  }
]
```

### 6. Run the Application

```bash
streamlit run healthcare_streamlit_app.py
```

The application will be available at: `http://localhost:8501`

---

## 🚀 Usage Guide

### Getting Started

1. **Access the Application**: Open your browser and navigate to `http://localhost:8501`

2. **Set Up Researcher Profile**:
   - Enter your Researcher ID
   - Select your Project ID
   - Choose your primary Disease Focus

3. **Submit Research Queries**:
   - Enter your medical research question
   - Select the appropriate Query Type
   - Specify disease focus and urgency level

4. **Review and Approve**:
   - Review generated responses
   - Approve, reject, or request revisions
   - Add researcher notes as needed

### Query Types

- **Literature Review**: Comprehensive analysis of medical literature
- **Treatment Comparison**: Comparative analysis of different therapies
- **Clinical Question**: Clinical decision support and guidance
- **Drug Analysis**: Detailed drug efficacy and safety analysis

### Human-in-the-Loop Features

- **Approval Workflow**: Critical responses require human approval
- **Quality Scoring**: Automatic quality assessment with human override
- **Revision Requests**: Request modifications to generated content
- **Researcher Notes**: Add context and feedback to responses

---

## 📊 Memory Management

### Short-term Memory
- Active session queries and responses (limited to 5-7 items)
- Current research context and parameters
- Temporary state for ongoing research

### Long-term Memory
- Persistent literature summaries
- Treatment comparisons and findings
- Clinical question responses
- Researcher-specific project data

### Database Schema

The system uses SQLite with the following tables:
- `medical_queries`: Research queries and metadata
- `medical_responses`: Generated responses and approval status
- `literature_summaries`: Persistent literature analysis
- `treatment_comparisons`: Treatment comparison data

---

## 🔧 Configuration

### Environment Variables

Create a `.env` file for additional configuration:

```env
GOOGLE_API_KEY=your_google_api_key
DATABASE_PATH=healthcare_memory.db
LOG_LEVEL=INFO
MAX_SESSION_QUERIES=7
CONFIDENCE_THRESHOLD=0.6
```

### Customization Options

- **Memory Limits**: Adjust short-term memory size
- **Quality Thresholds**: Modify confidence and quality requirements
- **Agent Behavior**: Customize agent system messages
- **UI Themes**: Modify Streamlit styling and layout

---

## 📈 Analytics and Reporting

### Research Statistics
- Total queries and responses
- Approval rates and quality scores
- Disease focus distribution
- Researcher activity patterns

### Export Options
- **Word Documents**: Formatted research reports
- **CSV Files**: Structured data for analysis
- **PDF Reports**: Professional documentation
- **JSON Export**: Complete session data

---

## 🧪 Testing

### Unit Tests

```bash
# Run unit tests
python -m pytest tests/

# Run with coverage
python -m pytest --cov=. tests/
```

### Integration Tests

```bash
# Test healthcare agents
python -m pytest tests/test_healthcare_agents.py

# Test memory management
python -m pytest tests/test_memory_management.py

# Test state graph
python -m pytest tests/test_state_graph.py
```

---

## 🚀 Deployment

### Local Deployment

```bash
# Run with custom port
streamlit run healthcare_streamlit_app.py --server.port 8502

# Run with custom host
streamlit run healthcare_streamlit_app.py --server.address 0.0.0.0
```

### Production Deployment

For production deployment, consider:

1. **Environment Setup**: Use production-grade database (PostgreSQL)
2. **Security**: Implement authentication and authorization
3. **Scaling**: Use containerization (Docker) and orchestration
4. **Monitoring**: Add logging and performance monitoring
5. **Backup**: Implement regular database backups

---

## 🤝 Contributing

### Development Setup

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

### Code Standards

- Follow PEP 8 style guidelines
- Add type hints for all functions
- Include docstrings for classes and methods
- Write comprehensive tests
- Update documentation as needed

---

## 📚 Key Concepts

### Agent Architecture
- **Specialized Agents**: Each agent has specific medical expertise
- **Multi-Agent Collaboration**: Agents work together for complex queries
- **State Management**: LangGraph orchestrates agent interactions

### Memory System
- **AgentState**: Central state management with Pydantic models
- **Persistent Storage**: SQLite database for long-term memory
- **Session Management**: Short-term memory for active research

### Human-in-the-Loop
- **Approval Workflow**: Critical content requires human approval
- **Quality Control**: Automatic quality assessment with human override
- **Feedback Integration**: Researcher notes and revision requests

---

## 🔒 Security and Privacy

### Data Protection
- All medical data is stored locally
- No external data transmission beyond API calls
- Researcher data is isolated by researcher ID

### API Security
- API keys are stored in configuration files
- No hardcoded credentials in source code
- Environment variable support for sensitive data

---

## 📞 Support

### Documentation
- Comprehensive README with setup instructions
- Inline code documentation
- API reference for all modules

### Troubleshooting

Common issues and solutions:

1. **Import Errors**: Ensure all dependencies are installed
2. **API Errors**: Verify Gemini API key configuration
3. **Database Issues**: Check SQLite file permissions
4. **Memory Issues**: Monitor session memory usage

### Contact

For support and questions:
- Create an issue in the repository
- Check the documentation
- Review the troubleshooting guide

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🙏 Acknowledgments

- **Google Gemini**: Advanced language model capabilities
- **AutoGen**: Multi-agent conversation framework
- **LangGraph**: State management and workflow orchestration
- **Streamlit**: Interactive web application framework
- **MediSyn Labs**: Healthcare research requirements and use cases

---

## 🔮 Future Enhancements

### Planned Features
- **Multi-language Support**: Support for non-English medical literature
- **Advanced Analytics**: Machine learning-based insights
- **Integration APIs**: Connect with medical databases (PubMed, etc.)
- **Mobile App**: Native mobile application for researchers
- **Collaborative Features**: Multi-researcher collaboration tools

### Research Areas
- **Clinical Trial Analysis**: Specialized agents for trial data
- **Drug Interaction Checking**: Safety analysis and interaction detection
- **Patient Population Analysis**: Demographic and comorbidity considerations
- **Real-time Literature Updates**: Automated literature monitoring

---

*Built with ❤️ for the medical research community*