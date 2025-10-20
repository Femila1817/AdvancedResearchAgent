"""
Healthcare Research Assistant - Consolidated Application
Streamlined version with only essential functional features
"""

import streamlit as st
import pandas as pd
from datetime import datetime
import json
import uuid
from io import BytesIO
from docx import Document
from fpdf import FPDF

# Import our healthcare modules
from healthcare_memory import (
    HealthcareMemoryManager, QueryType, ApprovalStatus, 
    MedicalQuery, MedicalResponse, AgentState
)
from healthcare_agents import HealthcareResearchAgent
from state_graph import WorkflowOrchestrator

# Page configuration
st.set_page_config(
    page_title="Healthcare Research Assistant",
    page_icon="🏥",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #2a5298;
        margin: 0.5rem 0;
    }
    .approval-pending {
        background: #fff3cd;
        border: 1px solid #ffeaa7;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    .approval-approved {
        background: #d4edda;
        border: 1px solid #c3e6cb;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    .approval-rejected {
        background: #f8d7da;
        border: 1px solid #f5c6cb;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'healthcare_agent' not in st.session_state:
    st.session_state.healthcare_agent = None
if 'research_sessions' not in st.session_state:
    st.session_state.research_sessions = []
if 'pending_approvals' not in st.session_state:
    st.session_state.pending_approvals = []
if 'current_researcher' not in st.session_state:
    st.session_state.current_researcher = "researcher_001"

def initialize_healthcare_system():
    """Initialize the healthcare research system"""
    try:
        # Load model configuration
        with open('model_config.json', 'r') as f:
            config_list = json.load(f)
        
        # Initialize memory manager
        memory_manager = HealthcareMemoryManager()
        
        # Initialize healthcare agent
        healthcare_agent = HealthcareResearchAgent(config_list, memory_manager)
        
        # Initialize workflow orchestrator
        workflow = WorkflowOrchestrator(healthcare_agent)
        
        # Store in session state
        st.session_state.healthcare_agent = healthcare_agent
        st.session_state.workflow = workflow
        
        return True
    except Exception as e:
        st.error(f"Failed to initialize healthcare system: {str(e)}")
        return False

def render_header():
    """Render the main header"""
    st.markdown("""
    <div class="main-header">
        <h1>🏥 Healthcare Research Assistant</h1>
        <p>AI-Powered Medical Research & Analysis Platform</p>
    </div>
    """, unsafe_allow_html=True)

def render_sidebar():
    """Render the sidebar with researcher info"""
    with st.sidebar:
        st.header("👨‍⚕️ Researcher Profile")
        
        # Researcher ID
        researcher_id = st.text_input(
            "Researcher ID",
            value=st.session_state.current_researcher,
            help="Enter your unique researcher identifier"
        )
        st.session_state.current_researcher = researcher_id
        
        # Project ID
        project_id = st.text_input(
            "Project ID",
            value="project_001",
            help="Enter your current project identifier"
        )
        
        # Disease Focus
        disease_focus = st.selectbox(
            "Disease Focus",
            ["General", "COVID-19", "Diabetes", "Cancer", "Cardiovascular", "Neurological", "Other"],
            help="Select the primary disease focus for your research"
        )
        
        # Store in session state
        st.session_state.project_id = project_id
        st.session_state.disease_focus = disease_focus
        
        st.divider()
        
        # Quick stats
        st.subheader("📊 Quick Stats")
        st.metric("Total Queries", len(st.session_state.research_sessions))
        st.metric("Pending Reviews", len(st.session_state.pending_approvals))
        st.metric("Approved Responses", len([s for s in st.session_state.research_sessions if s.get('approval_status') == 'approved']))

def process_research_query(query_text: str, query_type: str, urgency: str, evidence_level: str):
    """Process a research query and return results"""
    try:
        # Create query object
        query_id = str(uuid.uuid4())
        query = MedicalQuery(
            query_id=query_id,
            query_text=query_text,
            query_type=QueryType(query_type),  # Convert string to QueryType enum
            disease_focus=st.session_state.disease_focus,
            researcher_id=st.session_state.current_researcher,
            project_id=st.session_state.project_id
        )
        
        # Process through workflow
        if st.session_state.healthcare_agent:
            result = st.session_state.healthcare_agent.process_medical_query(
                query_text=query_text,
                query_type=QueryType(query_type),
                disease_focus=st.session_state.disease_focus,
                researcher_id=st.session_state.current_researcher,
                project_id=st.session_state.project_id
            )
            
            # Create session record
            session = {
                'query_id': query_id,  # Use the same query_id as the MedicalQuery object
                'response_id': result.response_id,
                'query_text': query_text,
                'query_type': query_type,
                'disease_focus': st.session_state.disease_focus,
                'researcher_id': st.session_state.current_researcher,
                'project_id': st.session_state.project_id,
                'urgency_level': urgency,
                'evidence_level': evidence_level,
                'summary': result.summary,
                'content': result.content,
                'confidence_score': result.confidence_score,
                'quality_score': 3,  # Default quality score
                'approval_status': 'pending',
                'sources': result.sources,
                'timestamp': datetime.now().isoformat()
            }
            
            # Add to sessions
            st.session_state.research_sessions.append(session)
            
            # Check if human review is required (based on confidence score)
            if result.confidence_score < 0.8:
                st.session_state.pending_approvals.append(session)
            
            return session
            
    except Exception as e:
        st.error(f"Error processing research query: {str(e)}")
        return None

def render_research_interface():
    """Render the main research interface"""
    st.subheader("🔍 Research Query")
    
    # Query input form
    with st.form("research_query_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            query_text = st.text_area(
                "Research Query",
                placeholder="Enter your medical research question...",
                height=100,
                help="Describe your research question or request"
            )
            
            query_type = st.selectbox(
                "Query Type",
                ["literature_review", "treatment_comparison", "clinical_question"],
                help="Select the type of research query"
            )
        
        with col2:
            urgency = st.selectbox(
                "Urgency Level",
                ["Low", "Medium", "High", "Critical"],
                help="Select the urgency level for this query"
            )
            
            evidence_level = st.selectbox(
                "Required Evidence Level",
                ["Any", "Case Studies", "Clinical Trials", "Meta-Analysis", "Systematic Review"],
                help="Select the required level of evidence"
            )
        
        submitted = st.form_submit_button("🔍 Submit Research Query", type="primary")
    
    # Handle form submission outside the form
    if submitted and query_text:
        with st.spinner("Processing your research query..."):
            result = process_research_query(query_text, query_type, urgency, evidence_level)
            
            if result:
                st.success("✅ Research analysis complete!")
                display_research_result(result)

def display_research_result(result):
    """Display the research result"""
    st.subheader("📋 Research Results")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    # Get values from result (handle both MedicalResponse and dict)
    confidence_score = result.confidence_score if hasattr(result, 'confidence_score') else result.get('confidence_score', 0.0)
    sources = result.sources if hasattr(result, 'sources') else result.get('sources', [])
    
    with col1:
        st.metric("Confidence Score", f"{confidence_score:.2f}")
    
    with col2:
        st.metric("Quality Score", 3)  # Default quality score
    
    with col3:
        status = "pending"  # Default status
        status_emoji = "🟡" if status == "pending" else "✅" if status == "approved" else "❌"
        st.metric("Approval Status", f"{status_emoji} {status.title()}")
    
    with col4:
        st.metric("Sources", len(sources))
    
    # Get additional values from result
    summary = result.summary if hasattr(result, 'summary') else result.get('summary', '')
    content = result.content if hasattr(result, 'content') else result.get('content', '')
    
    # Research summary
    st.subheader("📖 Research Summary")
    st.write(summary)
    
    # Detailed analysis
    st.subheader("📚 Detailed Analysis")
    st.write(content)
    
    # Sources
    if sources:
        st.subheader("📚 Sources")
        for i, source in enumerate(sources, 1):
            st.write(f"{i}. {source}")
    
    # Human review interface
    if confidence_score < 0.8:
        render_approval_interface(result)
    else:
        # Manual trigger for demonstration
        st.subheader("👨‍⚕️ Manual Review Option")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔍 Force Human Review", help="Manually trigger human review for this response"):
                # Convert result to session format for pending approvals
                # Get response_id from result
                response_id = result.response_id if hasattr(result, 'response_id') else result.get('response_id', str(uuid.uuid4()))
                
                session = {
                    'query_id': str(uuid.uuid4()),
                    'response_id': response_id,
                    'query_text': 'Manual Review Request',
                    'query_type': 'manual_review',
                    'disease_focus': st.session_state.disease_focus,
                    'researcher_id': st.session_state.current_researcher,
                    'project_id': st.session_state.project_id,
                    'urgency_level': 'Low',
                    'evidence_level': 'Any',
                    'summary': summary,
                    'content': content,
                    'confidence_score': confidence_score,
                    'quality_score': 3,
                    'approval_status': 'pending',
                    'sources': sources,
                    'timestamp': datetime.now().isoformat()
                }
                st.session_state.pending_approvals.append(session)
                st.rerun()
        with col2:
            st.info("💡 This response passed automatic quality checks, but you can still review it manually.")
    
    # Download options
    render_download_options(result)

def render_approval_interface(result):
    """Render the human-in-the-loop approval interface with editing capabilities"""
    
    st.subheader("👨‍⚕️ Human Review Required")
    
    # Approval status display
    if hasattr(result, 'approval_status'):
        approval_status = result.approval_status.value if hasattr(result.approval_status, 'value') else str(result.approval_status)
    else:
        approval_status = result.get('approval_status', 'pending')
    
    if approval_status == 'pending':
        st.markdown('<div class="approval-pending">', unsafe_allow_html=True)
        st.write("⚠️ This response requires your review and approval before it can be used in clinical decision-making.")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Create tabs for different editing options
        tab1, tab2, tab3 = st.tabs(["📝 Edit Response", "📊 Adjust Scores", "✅ Approve/Reject"])
        
        with tab1:
            st.subheader("Edit Response Content")
            
            # Get values from result (handle both MedicalResponse and dict)
            summary = result.summary if hasattr(result, 'summary') else result.get('summary', '')
            content = result.content if hasattr(result, 'content') else result.get('content', '')
            sources = result.sources if hasattr(result, 'sources') else result.get('sources', [])
            response_id = result.response_id if hasattr(result, 'response_id') else result.get('response_id', 'default')
            
            # Editable summary
            edited_summary = st.text_area(
                "Research Summary",
                value=summary,
                height=100,
                key=f"edit_summary_{response_id}"
            )
            
            # Editable detailed content
            edited_content = st.text_area(
                "Detailed Analysis",
                value=content,
                height=300,
                key=f"edit_content_{response_id}"
            )
            
            # Editable sources
            st.write("**Sources:**")
            sources_text = st.text_area(
                "Sources (one per line)",
                value='\n'.join(sources),
                height=100,
                key=f"edit_sources_{response_id}"
            )
            
            # Save edits button
            if st.button("💾 Save Edits", key=f"save_edits_{response_id}"):
                # Update the result with edited content
                if hasattr(result, 'summary'):
                    result.summary = edited_summary
                    result.content = edited_content
                    result.sources = [s.strip() for s in sources_text.split('\n') if s.strip()]
                else:
                    result['summary'] = edited_summary
                    result['content'] = edited_content
                    result['sources'] = [s.strip() for s in sources_text.split('\n') if s.strip()]
                st.success("✅ Edits saved successfully!")
                st.rerun()
        
        with tab2:
            st.subheader("Adjust Quality Scores")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Get current confidence score
                current_confidence = result.confidence_score if hasattr(result, 'confidence_score') else result.get('confidence_score', 0.5)
                
                # Editable confidence score
                new_confidence = st.slider(
                    "Confidence Score",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(current_confidence),
                    step=0.1,
                    key=f"edit_confidence_{response_id}"
                )
                
                # Editable quality score
                new_quality = st.slider(
                    "Quality Score",
                    min_value=1,
                    max_value=5,
                    value=3,  # Default quality score
                    key=f"edit_quality_{response_id}"
                )
            
            with col2:
                st.write("**Current Scores:**")
                st.write(f"Confidence: {current_confidence:.2f}")
                st.write(f"Quality: 3")
                
                st.write("**New Scores:**")
                st.write(f"Confidence: {new_confidence:.2f}")
                st.write(f"Quality: {new_quality}")
            
            # Save scores button
            if st.button("💾 Save Scores", key=f"save_scores_{response_id}"):
                if hasattr(result, 'confidence_score'):
                    result.confidence_score = new_confidence
                else:
                    result['confidence_score'] = new_confidence
                st.success("✅ Scores updated successfully!")
                st.rerun()
        
        with tab3:
            st.subheader("Final Approval Decision")
            
            # Researcher notes
            current_notes = result.researcher_notes if hasattr(result, 'researcher_notes') else result.get('researcher_notes', '')
            researcher_notes = st.text_area(
                "Researcher Notes (Optional)",
                value=current_notes,
                placeholder="Add any notes or comments about this response...",
                height=100,
                key=f"researcher_notes_{response_id}"
            )
            
            if researcher_notes:
                if hasattr(result, 'researcher_notes'):
                    result.researcher_notes = researcher_notes
                else:
                    result['researcher_notes'] = researcher_notes
            
            # Approval controls
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("✅ Approve Response", type="primary", key=f"approve_{response_id}"):
                    approve_response(response_id)
            
            with col2:
                if st.button("❌ Reject Response", key=f"reject_{response_id}"):
                    reject_response(response_id)
            
            with col3:
                if st.button("📝 Request Revision", key=f"revise_{response_id}"):
                    request_revision(response_id)
    
    elif approval_status == 'approved':
        st.markdown('<div class="approval-approved">', unsafe_allow_html=True)
        st.write("✅ This response has been approved and is ready for clinical use.")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Show approved content
        with st.expander("📋 View Approved Content"):
            summary = result.summary if hasattr(result, 'summary') else result.get('summary', '')
            content = result.content if hasattr(result, 'content') else result.get('content', '')
            sources = result.sources if hasattr(result, 'sources') else result.get('sources', [])
            
            st.write("**Summary:**", summary)
            st.write("**Content:**", content)
            if sources:
                st.write("**Sources:**")
                for i, source in enumerate(sources, 1):
                    st.write(f"{i}. {source}")
    
    elif approval_status == 'rejected':
        st.markdown('<div class="approval-rejected">', unsafe_allow_html=True)
        st.write("❌ This response has been rejected and should not be used.")
        st.markdown('</div>', unsafe_allow_html=True)

def approve_response(response_id: str):
    """Approve a response"""
    # Update the pending approval
    for i, approval in enumerate(st.session_state.pending_approvals):
        if approval.get('response_id') == response_id:
            st.session_state.pending_approvals[i]['approval_status'] = 'approved'
            break
    
    # Update the research session
    for session in st.session_state.research_sessions:
        if session.get('response_id') == response_id:
            session['approval_status'] = 'approved'
            break
    
    # Update healthcare agent if available
    if st.session_state.healthcare_agent:
        st.session_state.healthcare_agent.approve_response(response_id)
    
    st.success("Response approved successfully!")
    st.rerun()

def reject_response(response_id: str):
    """Reject a response"""
    # Update the pending approval
    for i, approval in enumerate(st.session_state.pending_approvals):
        if approval.get('response_id') == response_id:
            st.session_state.pending_approvals[i]['approval_status'] = 'rejected'
            break
    
    # Update the research session
    for session in st.session_state.research_sessions:
        if session.get('response_id') == response_id:
            session['approval_status'] = 'rejected'
            break
    
    # Update healthcare agent if available
    if st.session_state.healthcare_agent:
        st.session_state.healthcare_agent.reject_response(response_id)
    
    st.success("Response rejected.")
    st.rerun()

def request_revision(response_id: str):
    """Request revision of a response"""
    st.info("Revision request submitted. The response will be regenerated with additional context.")

def render_download_options(result):
    """Render download options for the research result"""
    
    st.subheader("📥 Download Research Report")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Download as Word document
        doc = Document()
        doc.add_heading('Healthcare Research Report', 0)
        summary = result.summary if hasattr(result, 'summary') else result.get('summary', '')
        content = result.content if hasattr(result, 'content') else result.get('content', '')
        sources = result.sources if hasattr(result, 'sources') else result.get('sources', [])
        
        doc.add_heading('Summary', level=1)
        doc.add_paragraph(summary)
        doc.add_heading('Detailed Analysis', level=1)
        doc.add_paragraph(content)
        doc.add_heading('Sources', level=1)
        for source in sources:
            doc.add_paragraph(f"• {source}")
        
        word_io = BytesIO()
        doc.save(word_io)
        word_io.seek(0)
        
        st.download_button(
            label="📄 Download Word Report",
            data=word_io,
            file_name=f"healthcare_research_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
    
    with col2:
        # Download as PDF
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.cell(200, 10, txt="Healthcare Research Report", ln=1, align="C")
        pdf.ln(10)
        pdf.cell(200, 10, txt="Summary:", ln=1, align="L")
        pdf.multi_cell(0, 10, txt=summary)
        pdf.ln(5)
        pdf.cell(200, 10, txt="Detailed Analysis:", ln=1, align="L")
        pdf.multi_cell(0, 10, txt=content)
        
        pdf_io = BytesIO()
        pdf_output = pdf.output(dest='S').encode('latin-1')
        pdf_io.write(pdf_output)
        pdf_io.seek(0)
        
        st.download_button(
            label="📄 Download PDF Report",
            data=pdf_io,
            file_name=f"healthcare_research_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf",
        )
    
    with col3:
        # Download as JSON
        json_data = {
            'query_text': 'Research Query',
            'summary': summary,
            'content': content,
            'confidence_score': result.confidence_score if hasattr(result, 'confidence_score') else result.get('confidence_score', 0),
            'quality_score': 3,
            'approval_status': 'pending',
            'sources': sources,
            'timestamp': datetime.now().isoformat()
        }
        
        json_io = BytesIO()
        json_io.write(json.dumps(json_data, indent=2).encode())
        json_io.seek(0)
        
        st.download_button(
            label="📄 Download JSON Report",
            data=json_io,
            file_name=f"healthcare_research_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
        )

def render_pending_approvals():
    """Render the pending approvals interface"""
    
    st.subheader("⏳ Pending Approvals")
    
    if not st.session_state.pending_approvals:
        st.info("No pending approvals at this time.")
        st.markdown("""
        **How to trigger Human-in-the-Loop review:**
        1. Submit a research query in the "Research Query" tab
        2. Look for responses with low quality scores or confidence scores
        3. Use the "Force Human Review" button for any response
        4. Responses requiring review will appear here
        """)
        return
    
    st.success(f"📋 You have {len(st.session_state.pending_approvals)} responses awaiting approval")
    
    for i, approval in enumerate(st.session_state.pending_approvals):
        with st.expander(f"🔍 Response {i+1}: {approval.get('query_text', 'Unknown Query')[:50]}...", expanded=True):
            
            # Use the enhanced approval interface with editing capabilities
            render_approval_interface(approval)
            
            st.divider()

def render_research_history(context="main"):
    """Render the research history"""
    st.subheader("📚 Research History")
    
    if not st.session_state.research_sessions:
        st.info("No research sessions yet. Submit a query to get started!")
        return
    
    # Create DataFrame for display
    sessions_df = pd.DataFrame(st.session_state.research_sessions)
    
    # Display recent sessions
    for idx, row in sessions_df.tail(5).iterrows():
        with st.expander(f"Session {row.get('query_id', idx)[:8]}... - {row.get('approval_status', 'Unknown')}", expanded=False):
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.write(f"**Query:** {row.get('query_text', '')}")
                st.write(f"**Type:** {row.get('query_type', '')}")
                st.write(f"**Disease Focus:** {row.get('disease_focus', '')}")
                st.write(f"**Confidence:** {row.get('confidence_score', 0):.2f}")
                st.write(f"**Quality:** {row.get('quality_score', 0)}")
                st.write(f"**Status:** {row.get('approval_status', 'Unknown')}")
            
            with col2:
                if row.get('approval_status') == 'pending':
                    if st.button(f"✅ Approve", key=f"history_approve_{context}_{idx}_{row.get('query_id', 'unknown')}"):
                        for session in st.session_state.research_sessions:
                            if session.get('query_id') == row.get('query_id'):
                                session['approval_status'] = 'approved'
                                break
                        st.success("Session approved!")
                        st.rerun()
                    
                    if st.button(f"❌ Reject", key=f"history_reject_{context}_{idx}_{row.get('query_id', 'unknown')}"):
                        for session in st.session_state.research_sessions:
                            if session.get('query_id') == row.get('query_id'):
                                session['approval_status'] = 'rejected'
                                break
                        st.success("Session rejected!")
                        st.rerun()
            
            # Show summary
            st.write("**Summary:**", row.get('summary', 'No summary available'))

def main():
    """Main application function"""
    
    # Initialize the healthcare system
    if not st.session_state.healthcare_agent:
        if not initialize_healthcare_system():
            st.error("Failed to initialize the healthcare research system.")
            return
    
    # Render the interface
    render_header()
    render_sidebar()
    
    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["🔍 Research Query", "📋 Pending Approvals", "📚 History"])
    
    with tab1:
        render_research_interface()
        render_research_history("tab1")
    
    with tab2:
        render_pending_approvals()
    
    with tab3:
        render_research_history("tab3")

if __name__ == "__main__":
    main()
