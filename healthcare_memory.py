"""
Healthcare Research Assistant Memory Management System
Implements AgentState with short-term and long-term memory for medical research
"""

from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field
from datetime import datetime
import sqlite3
import json
import os
from dataclasses import dataclass, asdict, field
from enum import Enum

class QueryType(Enum):
    LITERATURE_REVIEW = "literature_review"
    TREATMENT_COMPARISON = "treatment_comparison"
    CLINICAL_QUESTION = "clinical_question"
    DRUG_ANALYSIS = "drug_analysis"
    TRIAL_SUMMARY = "trial_summary"

class ApprovalStatus(Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    NEEDS_REVISION = "needs_revision"

@dataclass
class MedicalQuery:
    """Represents a medical research query"""
    query_id: str
    query_text: str
    query_type: QueryType
    disease_focus: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)
    researcher_id: Optional[str] = None
    project_id: Optional[str] = None

@dataclass
class MedicalResponse:
    """Represents a medical research response"""
    response_id: str
    query_id: str
    content: str
    summary: str
    confidence_score: float
    sources: List[str]
    approval_status: ApprovalStatus = ApprovalStatus.PENDING
    timestamp: datetime = field(default_factory=datetime.now)
    researcher_notes: Optional[str] = None

@dataclass
class AgentState:
    """Healthcare Research Agent State with memory management"""
    # Short-term memory (current session)
    current_queries: List[MedicalQuery] = field(default_factory=list)
    current_responses: List[MedicalResponse] = field(default_factory=list)
    session_id: str = ""
    
    # Long-term memory (persistent storage)
    literature_summaries: Dict[str, str] = field(default_factory=dict)
    treatment_comparisons: Dict[str, str] = field(default_factory=dict)
    clinical_findings: Dict[str, str] = field(default_factory=dict)
    
    # Metadata
    researcher_id: str = ""
    project_id: str = ""
    disease_focus: str = ""
    
    # Session management
    total_queries: int = 0
    approved_responses: int = 0
    last_activity: datetime = field(default_factory=datetime.now)

class HealthcareMemoryManager:
    """Manages healthcare research memory with SQLite persistence"""
    
    def __init__(self, db_path: str = "healthcare_memory.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize SQLite database for persistent memory"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create tables
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS medical_queries (
                query_id TEXT PRIMARY KEY,
                query_text TEXT NOT NULL,
                query_type TEXT NOT NULL,
                disease_focus TEXT,
                timestamp TEXT NOT NULL,
                researcher_id TEXT,
                project_id TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS medical_responses (
                response_id TEXT PRIMARY KEY,
                query_id TEXT NOT NULL,
                content TEXT NOT NULL,
                summary TEXT NOT NULL,
                confidence_score REAL NOT NULL,
                sources TEXT NOT NULL,
                approval_status TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                researcher_notes TEXT,
                FOREIGN KEY (query_id) REFERENCES medical_queries (query_id)
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS literature_summaries (
                summary_id TEXT PRIMARY KEY,
                topic TEXT NOT NULL,
                content TEXT NOT NULL,
                disease_focus TEXT,
                timestamp TEXT NOT NULL,
                researcher_id TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS treatment_comparisons (
                comparison_id TEXT PRIMARY KEY,
                treatments TEXT NOT NULL,
                disease TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                researcher_id TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def save_query(self, query: MedicalQuery):
        """Save a medical query to long-term memory"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO medical_queries 
            (query_id, query_text, query_type, disease_focus, timestamp, researcher_id, project_id)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            query.query_id,
            query.query_text,
            query.query_type.value,
            query.disease_focus,
            query.timestamp.isoformat(),
            query.researcher_id,
            query.project_id
        ))
        
        conn.commit()
        conn.close()
    
    def save_response(self, response: MedicalResponse):
        """Save a medical response to long-term memory"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO medical_responses 
            (response_id, query_id, content, summary, confidence_score, sources, 
             approval_status, timestamp, researcher_notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            response.response_id,
            response.query_id,
            response.content,
            response.summary,
            response.confidence_score,
            json.dumps(response.sources),
            response.approval_status.value,
            response.timestamp.isoformat(),
            response.researcher_notes
        ))
        
        conn.commit()
        conn.close()
    
    def get_recent_queries(self, researcher_id: str, limit: int = 5) -> List[MedicalQuery]:
        """Retrieve recent queries for a researcher"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT query_id, query_text, query_type, disease_focus, timestamp, researcher_id, project_id
            FROM medical_queries 
            WHERE researcher_id = ? 
            ORDER BY timestamp DESC 
            LIMIT ?
        ''', (researcher_id, limit))
        
        queries = []
        for row in cursor.fetchall():
            query = MedicalQuery(
                query_id=row[0],
                query_text=row[1],
                query_type=QueryType(row[2]),
                disease_focus=row[3],
                timestamp=datetime.fromisoformat(row[4]),
                researcher_id=row[5],
                project_id=row[6]
            )
            queries.append(query)
        
        conn.close()
        return queries
    
    def get_approved_responses(self, researcher_id: str, disease_focus: str = None) -> List[MedicalResponse]:
        """Retrieve approved responses for a researcher"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if disease_focus:
            cursor.execute('''
                SELECT mr.response_id, mr.query_id, mr.content, mr.summary, mr.confidence_score,
                       mr.sources, mr.approval_status, mr.timestamp, mr.researcher_notes
                FROM medical_responses mr
                JOIN medical_queries mq ON mr.query_id = mq.query_id
                WHERE mq.researcher_id = ? AND mq.disease_focus = ? AND mr.approval_status = 'approved'
                ORDER BY mr.timestamp DESC
            ''', (researcher_id, disease_focus))
        else:
            cursor.execute('''
                SELECT mr.response_id, mr.query_id, mr.content, mr.summary, mr.confidence_score,
                       mr.sources, mr.approval_status, mr.timestamp, mr.researcher_notes
                FROM medical_responses mr
                JOIN medical_queries mq ON mr.query_id = mq.query_id
                WHERE mq.researcher_id = ? AND mr.approval_status = 'approved'
                ORDER BY mr.timestamp DESC
            ''', (researcher_id,))
        
        responses = []
        for row in cursor.fetchall():
            response = MedicalResponse(
                response_id=row[0],
                query_id=row[1],
                content=row[2],
                summary=row[3],
                confidence_score=row[4],
                sources=json.loads(row[5]),
                approval_status=ApprovalStatus(row[6]),
                timestamp=datetime.fromisoformat(row[7]),
                researcher_notes=row[8]
            )
            responses.append(response)
        
        conn.close()
        return responses
    
    def save_literature_summary(self, topic: str, content: str, disease_focus: str, researcher_id: str):
        """Save a literature summary to long-term memory"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        summary_id = f"lit_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hash(topic) % 10000}"
        
        cursor.execute('''
            INSERT OR REPLACE INTO literature_summaries 
            (summary_id, topic, content, disease_focus, timestamp, researcher_id)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            summary_id,
            topic,
            content,
            disease_focus,
            datetime.now().isoformat(),
            researcher_id
        ))
        
        conn.commit()
        conn.close()
        return summary_id
    
    def save_treatment_comparison(self, treatments: List[str], disease: str, content: str, researcher_id: str):
        """Save a treatment comparison to long-term memory"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        comparison_id = f"comp_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hash('_'.join(treatments)) % 10000}"
        
        cursor.execute('''
            INSERT OR REPLACE INTO treatment_comparisons 
            (comparison_id, treatments, disease, content, timestamp, researcher_id)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            comparison_id,
            json.dumps(treatments),
            disease,
            content,
            datetime.now().isoformat(),
            researcher_id
        ))
        
        conn.commit()
        conn.close()
        return comparison_id

class StateReducer:
    """Manages state transitions and memory updates"""
    
    def __init__(self, memory_manager: HealthcareMemoryManager):
        self.memory_manager = memory_manager
    
    def update_state(self, state: AgentState, new_query: MedicalQuery, new_response: MedicalResponse) -> AgentState:
        """Update agent state with new query and response"""
        # Add to short-term memory
        state.current_queries.append(new_query)
        state.current_responses.append(new_response)
        
        # Limit short-term memory to 5-7 queries
        if len(state.current_queries) > 7:
            # Move oldest queries to long-term memory
            oldest_query = state.current_queries.pop(0)
            self.memory_manager.save_query(oldest_query)
        
        if len(state.current_responses) > 7:
            oldest_response = state.current_responses.pop(0)
            self.memory_manager.save_response(oldest_response)
        
        # Update metadata
        state.total_queries += 1
        state.last_activity = datetime.now()
        
        # Update disease focus if specified
        if new_query.disease_focus:
            state.disease_focus = new_query.disease_focus
        
        return state
    
    def filter_queries(self, queries: List[MedicalQuery]) -> List[MedicalQuery]:
        """Filter out non-informational queries"""
        filtered = []
        for query in queries:
            # Filter out greetings and vague queries
            if len(query.query_text.strip()) > 10 and not query.query_text.lower().startswith(('hello', 'hi', 'hey')):
                filtered.append(query)
        return filtered

