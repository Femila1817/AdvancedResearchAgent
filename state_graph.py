"""
StateGraph implementation for Healthcare Research Assistant
Manages state transitions and workflow orchestration
"""

from typing import Dict, Any, List, Optional, TypedDict
from langgraph.graph import StateGraph, END
import json
from datetime import datetime
from healthcare_memory import MedicalQuery, MedicalResponse, QueryType, ApprovalStatus
from healthcare_agents import HealthcareResearchAgent

class HealthcareState(TypedDict):
    """State structure for LangGraph"""
    query_text: str
    query_type: str
    disease_focus: str
    researcher_id: str
    project_id: str
    response_content: str
    response_summary: str
    confidence_score: float
    sources: List[str]
    approval_status: str
    requires_human_review: bool
    quality_score: int

class HealthcareStateGraph:
    """StateGraph for managing healthcare research workflow"""
    
    def __init__(self, healthcare_agent: HealthcareResearchAgent):
        self.healthcare_agent = healthcare_agent
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the state graph with nodes and edges"""
        
        # Create the state graph
        workflow = StateGraph(HealthcareState)
        
        # Add nodes for different workflow steps
        workflow.add_node("query_analysis", self._analyze_query)
        workflow.add_node("response_generation", self._generate_response)
        workflow.add_node("quality_check", self._quality_check)
        workflow.add_node("human_review", self._human_review)
        workflow.add_node("response_delivery", self._deliver_response)
        
        # Define the workflow edges
        workflow.set_entry_point("query_analysis")
        
        workflow.add_edge("query_analysis", "response_generation")
        workflow.add_edge("response_generation", "quality_check")
        
        # Conditional edges based on quality check
        workflow.add_conditional_edges(
            "quality_check",
            self._should_require_human_review,
            {
                "human_review": "human_review",
                "response_delivery": "response_delivery"
            }
        )
        
        workflow.add_edge("human_review", "response_delivery")
        workflow.add_edge("response_delivery", END)
        
        return workflow.compile()
    
    def _analyze_query(self, state: HealthcareState) -> HealthcareState:
        """Analyze the incoming query and determine its type"""
        query_text = state["query_text"].lower()
        
        # Determine query type based on keywords
        if any(keyword in query_text for keyword in ['compare', 'comparison', 'versus', 'vs', 'better']):
            state["query_type"] = "treatment_comparison"
        elif any(keyword in query_text for keyword in ['literature', 'study', 'research', 'paper', 'trial']):
            state["query_type"] = "literature_review"
        elif any(keyword in query_text for keyword in ['diagnose', 'symptom', 'treatment', 'therapy', 'clinical']):
            state["query_type"] = "clinical_question"
        else:
            state["query_type"] = "literature_review"  # Default
        
        # Update disease focus if detected
        disease_keywords = {
            'diabetes': 'diabetes',
            'cancer': 'oncology',
            'heart': 'cardiology',
            'covid': 'infectious_disease',
            'alzheimer': 'neurology',
            'asthma': 'pulmonology',
            'arthritis': 'rheumatology'
        }
        
        for keyword, disease in disease_keywords.items():
            if keyword in query_text:
                state["disease_focus"] = disease
                break
        
        return state
    
    def _generate_response(self, state: HealthcareState) -> HealthcareState:
        """Generate response using the healthcare agent"""
        try:
            # Create medical query object
            query = MedicalQuery(
                query_id=f"query_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                query_text=state["query_text"],
                query_type=QueryType(state["query_type"]),
                disease_focus=state["disease_focus"],
                researcher_id=state["researcher_id"],
                project_id=state["project_id"]
            )
            
            # Generate response using the healthcare agent
            response = self.healthcare_agent.process_medical_query(
                query_text=state["query_text"],
                query_type=QueryType(state["query_type"]),
                researcher_id=state["researcher_id"],
                disease_focus=state["disease_focus"],
                project_id=state["project_id"]
            )
            
            # Update state with response
            state["response_content"] = response.content
            state["response_summary"] = response.summary
            state["confidence_score"] = response.confidence_score
            state["sources"] = response.sources
            state["approval_status"] = response.approval_status.value
            
        except Exception as e:
            # Fallback response if agent fails
            state["response_content"] = f"Error generating response: {str(e)}"
            state["response_summary"] = "Unable to generate summary due to error"
            state["confidence_score"] = 0.0
            state["sources"] = ["Error"]
            state["approval_status"] = "pending"
        
        return state
    
    def _quality_check(self, state: HealthcareState) -> HealthcareState:
        """Perform quality check on the generated response"""
        quality_score = 0
        
        # Check response length
        if len(state["response_content"]) > 200:
            quality_score += 1
        
        # Check for medical terminology
        medical_terms = ['study', 'clinical', 'treatment', 'patient', 'efficacy', 'safety', 'evidence']
        term_count = sum(1 for term in medical_terms if term.lower() in state["response_content"].lower())
        if term_count >= 3:
            quality_score += 1
        
        # Check confidence score
        if state["confidence_score"] > 0.7:
            quality_score += 1
        
        # Check for sources
        if state["sources"]:
            quality_score += 1
        
        state["quality_score"] = quality_score
        
        return state
    
    def _should_require_human_review(self, state: HealthcareState) -> str:
        """Determine if human review is required"""
        # Require human review for low quality responses or high-stakes queries
        # Lowered thresholds for demonstration purposes
        if state["quality_score"] < 3 or state["confidence_score"] < 0.8:
            return "human_review"
        
        return "response_delivery"
    
    def _human_review(self, state: HealthcareState) -> HealthcareState:
        """Handle human review process"""
        state["approval_status"] = "pending"
        state["requires_human_review"] = True
        return state
    
    def _deliver_response(self, state: HealthcareState) -> HealthcareState:
        """Deliver the final response"""
        return state
    
    def process_query(self, query_text: str, researcher_id: str, 
                     disease_focus: str = None, project_id: str = None) -> Dict[str, Any]:
        """Process a query through the state graph"""
        
        # Create initial state
        initial_state: HealthcareState = {
            "query_text": query_text,
            "query_type": "literature_review",
            "disease_focus": disease_focus or "",
            "researcher_id": researcher_id,
            "project_id": project_id or "",
            "response_content": "",
            "response_summary": "",
            "confidence_score": 0.0,
            "sources": [],
            "approval_status": "pending",
            "requires_human_review": False,
            "quality_score": 0
        }
        
        # Run the workflow
        final_state = self.graph.invoke(initial_state)
        
        # Extract results
        return {
            "query_text": final_state["query_text"],
            "query_type": final_state["query_type"],
            "disease_focus": final_state["disease_focus"],
            "content": final_state["response_content"],
            "summary": final_state["response_summary"],
            "confidence_score": final_state["confidence_score"],
            "sources": final_state["sources"],
            "approval_status": final_state["approval_status"],
            "requires_human_review": final_state["requires_human_review"],
            "quality_score": final_state["quality_score"]
        }

class WorkflowOrchestrator:
    """Orchestrates the healthcare research workflow"""
    
    def __init__(self, healthcare_agent: HealthcareResearchAgent):
        self.healthcare_agent = healthcare_agent
        self.state_graph = HealthcareStateGraph(healthcare_agent)
    
    def handle_research_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Handle a research request through the complete workflow"""
        
        query_text = request.get("query", "")
        researcher_id = request.get("researcher_id", "default_researcher")
        disease_focus = request.get("disease_focus")
        project_id = request.get("project_id")
        
        if not query_text:
            return {"error": "No query provided"}
        
        # Process through state graph
        result = self.state_graph.process_query(
            query_text=query_text,
            researcher_id=researcher_id,
            disease_focus=disease_focus,
            project_id=project_id
        )
        
        return result
    
    def get_workflow_status(self, session_id: str) -> Dict[str, Any]:
        """Get the current status of a workflow session"""
        return {
            "session_id": session_id,
            "status": "completed",
            "timestamp": datetime.now().isoformat()
        }