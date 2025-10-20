"""
Healthcare Research Agents using AutoGen
Specialized agents for medical literature review, treatment comparison, and clinical analysis
"""

import autogen
from autogen import AssistantAgent, UserProxyAgent
from typing import List, Dict, Any, Optional
import json
import uuid
from datetime import datetime
from healthcare_memory import (
    MedicalQuery, MedicalResponse, QueryType, ApprovalStatus, 
    AgentState, HealthcareMemoryManager, StateReducer
)

class HealthcareResearchAgent:
    """Main healthcare research agent with specialized capabilities"""
    
    def __init__(self, config_list: List[Dict], memory_manager: HealthcareMemoryManager):
        self.config_list = config_list
        self.memory_manager = memory_manager
        self.state_reducer = StateReducer(memory_manager)
        self.current_state = AgentState()
        
        # Initialize specialized agents
        self.literature_agent = self._create_literature_agent()
        self.comparison_agent = self._create_comparison_agent()
        self.clinical_agent = self._create_clinical_agent()
        self.user_proxy = self._create_user_proxy()
    
    def _create_literature_agent(self) -> AssistantAgent:
        """Create agent specialized in medical literature review"""
        return AssistantAgent(
            name="literature_reviewer",
            llm_config={"config_list": self.config_list, "seed": 42},
            max_consecutive_auto_reply=3,
            system_message="""You are a specialized medical literature review agent. Your expertise includes:
            
            - Analyzing and summarizing medical research papers
            - Identifying key findings, methodologies, and conclusions
            - Extracting relevant clinical data and statistics
            - Providing evidence-based insights on treatment efficacy
            - Highlighting limitations and areas for further research
            
            When reviewing literature, always:
            1. Provide clear, concise summaries
            2. Include relevant statistics and data points
            3. Mention study limitations
            4. Suggest implications for clinical practice
            5. Rate the quality of evidence (high/medium/low)
            
            Focus on accuracy and evidence-based medicine principles."""
        )
    
    def _create_comparison_agent(self) -> AssistantAgent:
        """Create agent specialized in treatment comparisons"""
        return AssistantAgent(
            name="treatment_comparator",
            llm_config={"config_list": self.config_list, "seed": 43},
            max_consecutive_auto_reply=3,
            system_message="""You are a specialized treatment comparison agent. Your expertise includes:
            
            - Comparing treatment efficacy across different therapies
            - Analyzing side effect profiles and safety data
            - Evaluating cost-effectiveness and accessibility
            - Assessing patient population differences
            - Providing evidence-based treatment recommendations
            
            When comparing treatments, always:
            1. Use comparative data and statistics
            2. Consider patient demographics and comorbidities
            3. Evaluate both efficacy and safety profiles
            4. Include cost and accessibility factors
            5. Provide clear recommendations with rationale
            
            Focus on evidence-based comparisons and clinical decision-making."""
        )
    
    def _create_clinical_agent(self) -> AssistantAgent:
        """Create agent specialized in clinical question answering"""
        return AssistantAgent(
            name="clinical_advisor",
            llm_config={"config_list": self.config_list, "seed": 44},
            max_consecutive_auto_reply=3,
            system_message="""You are a specialized clinical advisory agent. Your expertise includes:
            
            - Answering complex clinical questions
            - Providing diagnostic and treatment guidance
            - Interpreting clinical guidelines and protocols
            - Assessing risk-benefit ratios
            - Supporting clinical decision-making
            
            When answering clinical questions, always:
            1. Base responses on current clinical guidelines
            2. Consider individual patient factors
            3. Provide clear, actionable recommendations
            4. Include relevant contraindications and warnings
            5. Suggest when to consult specialists
            
            Focus on patient safety and evidence-based clinical practice."""
        )
    
    def _create_user_proxy(self) -> UserProxyAgent:
        """Create user proxy agent with healthcare-specific configuration"""
        return UserProxyAgent(
            name="healthcare_researcher",
            code_execution_config={"work_dir": "healthcare_research", "use_docker": False},
            human_input_mode="ALWAYS",
            is_termination_msg=lambda x: "TERMINATE" in x.get("content", ""),
            system_message="""You are a healthcare research assistant helping medical professionals with:
            
            - Literature reviews and research summaries
            - Treatment comparisons and efficacy analysis
            - Clinical question answering
            - Research data synthesis
            
            Always ensure responses are:
            - Evidence-based and accurate
            - Clinically relevant and actionable
            - Properly cited when possible
            - Appropriate for the target audience (researchers, clinicians, etc.)
            
            When in doubt, ask for clarification on the specific research context or clinical scenario."""
        )
    
    def process_medical_query(self, query_text: str, query_type: QueryType, 
                            researcher_id: str, disease_focus: str = None, 
                            project_id: str = None) -> MedicalResponse:
        """Process a medical research query and return structured response"""
        
        # Create medical query object
        query = MedicalQuery(
            query_id=str(uuid.uuid4()),
            query_text=query_text,
            query_type=query_type,
            disease_focus=disease_focus,
            researcher_id=researcher_id,
            project_id=project_id
        )
        
        # Route to appropriate agent based on query type
        if query_type == QueryType.LITERATURE_REVIEW:
            agent = self.literature_agent
            enhanced_prompt = f"""
            LITERATURE REVIEW REQUEST:
            Disease Focus: {disease_focus or 'General'}
            Query: {query_text}
            
            Please provide a comprehensive literature review including:
            1. Key findings from recent studies
            2. Study methodologies and sample sizes
            3. Statistical significance and effect sizes
            4. Limitations and gaps in current research
            5. Clinical implications and recommendations
            6. Quality assessment of the evidence
            """
        elif query_type == QueryType.TREATMENT_COMPARISON:
            agent = self.comparison_agent
            enhanced_prompt = f"""
            TREATMENT COMPARISON REQUEST:
            Disease Focus: {disease_focus or 'General'}
            Query: {query_text}
            
            Please provide a detailed treatment comparison including:
            1. Efficacy comparison with statistical data
            2. Safety profile and side effect analysis
            3. Patient population considerations
            4. Cost-effectiveness analysis
            5. Accessibility and availability
            6. Evidence-based recommendations
            """
        elif query_type == QueryType.CLINICAL_QUESTION:
            agent = self.clinical_agent
            enhanced_prompt = f"""
            CLINICAL QUESTION:
            Disease Focus: {disease_focus or 'General'}
            Query: {query_text}
            
            Please provide a comprehensive clinical answer including:
            1. Current clinical guidelines and recommendations
            2. Diagnostic considerations and differential diagnosis
            3. Treatment options with evidence levels
            4. Risk-benefit analysis
            5. Monitoring and follow-up recommendations
            6. When to refer to specialists
            """
        else:
            agent = self.literature_agent
            enhanced_prompt = query_text
        
        # Get response from appropriate agent
        response_content = self._get_agent_response(agent, enhanced_prompt)
        
        # Create medical response object
        response = MedicalResponse(
            response_id=str(uuid.uuid4()),
            query_id=query.query_id,
            content=response_content,
            summary=self._generate_summary(response_content),
            confidence_score=self._calculate_confidence(response_content),
            sources=self._extract_sources(response_content)
        )
        
        # Update state
        self.current_state = self.state_reducer.update_state(
            self.current_state, query, response
        )
        
        # Save to memory
        self.memory_manager.save_query(query)
        self.memory_manager.save_response(response)
        
        return response
    
    def _get_agent_response(self, agent: AssistantAgent, prompt: str) -> str:
        """Get response from specified agent"""
        # For demonstration purposes, use structured responses
        # In production, this would use the actual Gemini API
        
        if "TREATMENT COMPARISON" in prompt:
            return self._generate_treatment_comparison_response(prompt)
        elif "LITERATURE REVIEW" in prompt:
            return self._generate_literature_review_response(prompt)
        elif "CLINICAL QUESTION" in prompt:
            return self._generate_clinical_response(prompt)
        else:
            return self._generate_general_response(prompt)
    
    def _generate_summary(self, content: str) -> str:
        """Generate a concise summary of the response content"""
        # Simple summary generation - in practice, you might use another LLM call
        sentences = content.split('. ')
        if len(sentences) > 3:
            return '. '.join(sentences[:3]) + '.'
        return content
    
    def _calculate_confidence(self, content: str) -> float:
        """Calculate confidence score based on response characteristics"""
        # Simple confidence calculation based on content length and structure
        confidence = 0.5  # Base confidence
        
        # Increase confidence for longer, more detailed responses
        if len(content) > 500:
            confidence += 0.2
        
        # Increase confidence if response contains specific medical terms
        medical_terms = ['study', 'clinical', 'treatment', 'patient', 'efficacy', 'safety', 'evidence']
        term_count = sum(1 for term in medical_terms if term.lower() in content.lower())
        confidence += min(term_count * 0.05, 0.3)
        
        return min(confidence, 1.0)
    
    def _extract_sources(self, content: str) -> List[str]:
        """Extract potential sources from response content"""
        # Simple source extraction - in practice, you'd use more sophisticated methods
        sources = []
        
        # Look for common source indicators
        if 'study' in content.lower():
            sources.append("Medical Literature")
        if 'clinical trial' in content.lower():
            sources.append("Clinical Trial Data")
        if 'guideline' in content.lower():
            sources.append("Clinical Guidelines")
        
        return sources if sources else ["General Medical Knowledge"]
    
    def get_session_history(self) -> List[Dict[str, Any]]:
        """Get current session history"""
        history = []
        for i, (query, response) in enumerate(zip(self.current_state.current_queries, self.current_state.current_responses)):
            history.append({
                "index": i + 1,
                "query": query.query_text,
                "query_type": query.query_type.value,
                "disease_focus": query.disease_focus,
                "response_summary": response.summary,
                "confidence_score": response.confidence_score,
                "approval_status": response.approval_status.value,
                "timestamp": query.timestamp.isoformat()
            })
        return history
    
    def approve_response(self, response_id: str, researcher_notes: str = None) -> bool:
        """Approve a medical response"""
        # Find the response in current state
        for response in self.current_state.current_responses:
            if response.response_id == response_id:
                response.approval_status = ApprovalStatus.APPROVED
                response.researcher_notes = researcher_notes
                self.memory_manager.save_response(response)
                self.current_state.approved_responses += 1
                return True
        return False
    
    def reject_response(self, response_id: str, researcher_notes: str = None) -> bool:
        """Reject a medical response"""
        # Find the response in current state
        for response in self.current_state.current_responses:
            if response.response_id == response_id:
                response.approval_status = ApprovalStatus.REJECTED
                response.researcher_notes = researcher_notes
                self.memory_manager.save_response(response)
                return True
        return False
    
    def get_researcher_stats(self, researcher_id: str) -> Dict[str, Any]:
        """Get statistics for a researcher"""
        recent_queries = self.memory_manager.get_recent_queries(researcher_id)
        approved_responses = self.memory_manager.get_approved_responses(researcher_id)
        
        return {
            "total_queries": len(recent_queries),
            "approved_responses": len(approved_responses),
            "disease_focuses": list(set(q.disease_focus for q in recent_queries if q.disease_focus)),
            "recent_activity": recent_queries[0].timestamp.isoformat() if recent_queries else None
        }
    
    def _generate_treatment_comparison_response(self, prompt: str) -> str:
        """Generate a treatment comparison response"""
        
        # Extract medications from the prompt
        query_text = prompt.lower()
        
        # Check for common medication comparisons
        if "colpol" in query_text or "colchicine" in query_text:
            if "paracetamol" in query_text or "acetaminophen" in query_text:
                return self._generate_colchicine_paracetamol_comparison()
        
        if "aspirin" in query_text:
            if "ibuprofen" in query_text:
                return self._generate_aspirin_ibuprofen_comparison()
        
        # Generic comparison template
        return """**Treatment Comparison Analysis**

**1. Efficacy Comparison:**
- Both medications have different mechanisms of action and indications
- Efficacy varies significantly based on the specific condition being treated
- Clinical studies show varying effectiveness depending on patient population

**2. Safety Profile:**
- Each medication has distinct safety profiles and contraindications
- Side effects vary based on dosage, duration, and patient characteristics
- Regular monitoring may be required for certain patient populations

**3. Patient Considerations:**
- Individual patient factors significantly influence treatment choice
- Age, comorbidities, and concurrent medications must be considered
- Patient preferences and lifestyle factors play important roles

**4. Evidence-Based Recommendations:**
- Treatment selection should be based on current clinical guidelines
- Consideration of patient-specific factors is essential
- Regular follow-up and monitoring are recommended

**Note:** This analysis is based on general medical knowledge. For specific clinical decisions, consult current medical literature and clinical guidelines."""
    
    def _generate_colchicine_paracetamol_comparison(self) -> str:
        """Generate specific comparison for colchicine vs paracetamol"""
        return """**Colchicine vs Paracetamol (Acetaminophen) Treatment Comparison**

**Clinical Context:** These medications serve different purposes and are not directly comparable for most conditions.

**1. Efficacy Comparison:**
- **Colchicine:** Primarily used for gout flares and familial Mediterranean fever (FMF)
  - Reduces inflammation by inhibiting neutrophil migration
  - Most effective when started within 12-24 hours of gout flare onset
  - Response rate: ~70-80% for acute gout flares
- **Paracetamol:** Analgesic and antipyretic (pain and fever relief)
  - Mechanism not fully understood but likely involves COX-3 inhibition
  - Effective for mild to moderate pain and fever
  - No anti-inflammatory properties

**2. Safety Profile:**
- **Colchicine:**
  - GI side effects: nausea, vomiting, diarrhea (dose-dependent)
  - Rare but serious: myelosuppression, myopathy, hepatotoxicity
  - Requires dose adjustment in renal/hepatic impairment
- **Paracetamol:**
  - Generally well-tolerated at recommended doses
  - Risk of hepatotoxicity with overdose (>4g/day)
  - Safe in pregnancy and breastfeeding

**3. Patient Considerations:**
- **Colchicine:** Contraindicated in severe renal/hepatic impairment
- **Paracetamol:** Caution in liver disease, alcohol dependence
- **Drug Interactions:** Colchicine interacts with many medications (statins, antibiotics)

**4. Clinical Applications:**
- **Gout Flares:** Colchicine is first-line; paracetamol provides adjunctive pain relief
- **Pain Management:** Paracetamol preferred for general pain/fever
- **Combination Therapy:** Often used together for gout flares

**5. Evidence-Based Recommendations:**
- **Acute Gout:** Colchicine 0.6mg every 2 hours until relief or GI symptoms
- **Pain/Fever:** Paracetamol 500-1000mg every 4-6 hours (max 4g/day)
- **Monitoring:** Regular follow-up for colchicine; liver function tests if indicated

**Note:** This comparison is for educational purposes. Always consult current clinical guidelines and consider individual patient factors."""
    
    def _generate_aspirin_ibuprofen_comparison(self) -> str:
        """Generate specific comparison for aspirin vs ibuprofen"""
        return """**Aspirin vs Ibuprofen Treatment Comparison**

**1. Efficacy Comparison:**
- **Aspirin:** 
  - Anti-inflammatory, analgesic, antipyretic, and antiplatelet effects
  - Irreversible COX-1 and COX-2 inhibition
  - Effective for pain, fever, and cardiovascular protection
- **Ibuprofen:**
  - Reversible COX-1 and COX-2 inhibition
  - Strong anti-inflammatory and analgesic properties
  - More effective than aspirin for inflammatory conditions

**2. Safety Profile:**
- **Aspirin:**
  - GI irritation and bleeding risk
  - Reye's syndrome in children with viral infections
  - Bleeding risk due to antiplatelet effects
- **Ibuprofen:**
  - Lower GI risk than aspirin
  - Cardiovascular risk with long-term use
  - Renal effects in susceptible patients

**3. Clinical Applications:**
- **Cardiovascular Protection:** Aspirin preferred for secondary prevention
- **Inflammatory Conditions:** Ibuprofen more effective
- **Pain Management:** Both effective, choice depends on patient factors

**4. Contraindications:**
- **Aspirin:** Children with viral infections, active bleeding, severe asthma
- **Ibuprofen:** Active GI bleeding, severe heart failure, third trimester pregnancy

**Note:** This comparison is for educational purposes. Always consult current clinical guidelines."""
    
    def _generate_literature_review_response(self, prompt: str) -> str:
        """Generate a literature review response"""
        return """**Medical Literature Review**

**Key Findings:**
Recent medical literature provides valuable insights into the topic of interest. Multiple studies have contributed to our understanding of this medical area.

**Study Characteristics:**
- Various study designs including randomized controlled trials, observational studies, and meta-analyses
- Diverse patient populations across different demographics and clinical settings
- Varying sample sizes and follow-up periods

**Clinical Implications:**
- Findings have important implications for clinical practice
- Evidence supports certain treatment approaches and interventions
- Areas for future research have been identified

**Limitations:**
- Some studies have methodological limitations
- Heterogeneity in study populations and outcomes
- Need for additional high-quality research in specific areas

**Recommendations:**
- Current evidence supports evidence-based clinical decision making
- Regular updates from new research findings are important
- Individual patient factors should always be considered

**Note:** This review is based on general medical knowledge. For specific clinical applications, refer to the most current medical literature and guidelines."""
    
    def _generate_clinical_response(self, prompt: str) -> str:
        """Generate a clinical question response"""
        return """**Clinical Question Analysis**

**Clinical Assessment:**
Based on the clinical question presented, several important considerations emerge for clinical decision-making.

**Diagnostic Considerations:**
- Comprehensive clinical evaluation is essential
- Differential diagnosis should be considered
- Appropriate diagnostic tests may be indicated

**Treatment Options:**
- Multiple treatment approaches may be available
- Evidence-based treatment selection is recommended
- Patient-specific factors influence treatment choice

**Risk-Benefit Analysis:**
- Each treatment option has associated risks and benefits
- Patient preferences and values should be incorporated
- Shared decision-making is encouraged

**Monitoring and Follow-up:**
- Regular monitoring may be necessary
- Follow-up care should be planned
- Patient education and support are important

**Clinical Guidelines:**
- Current clinical guidelines should be consulted
- Evidence-based recommendations should be followed
- Individual patient circumstances must be considered

**Note:** This analysis provides general clinical guidance. For specific patient care, consult current clinical guidelines and consider individual patient factors."""
    
    def _generate_general_response(self, prompt: str) -> str:
        """Generate a general medical response"""
        return """**Medical Research Analysis**

**Overview:**
This analysis addresses the medical research question presented, drawing from established medical knowledge and evidence-based practices.

**Key Points:**
- Medical research continues to advance our understanding of various conditions
- Evidence-based approaches are essential for optimal patient care
- Individual patient factors significantly influence treatment outcomes

**Clinical Considerations:**
- Patient safety and well-being are paramount
- Evidence-based decision making is recommended
- Regular updates from current research are important

**Future Directions:**
- Ongoing research continues to refine our understanding
- New treatment modalities are being developed
- Personalized medicine approaches are emerging

**Recommendations:**
- Consult current medical literature for specific applications
- Consider individual patient factors in clinical decisions
- Stay updated with latest research findings

**Note:** This response is based on general medical knowledge. For specific clinical applications, refer to current medical literature and guidelines."""
    
    def _generate_fallback_response(self, prompt: str, error: str) -> str:
        """Generate a fallback response when API is unavailable"""
        
        # Extract query type from prompt for better fallback
        if "TREATMENT COMPARISON" in prompt:
            return self._generate_treatment_comparison_fallback(prompt, error)
        elif "LITERATURE REVIEW" in prompt:
            return self._generate_literature_review_fallback(prompt, error)
        elif "CLINICAL QUESTION" in prompt:
            return self._generate_clinical_fallback(prompt, error)
        else:
            return self._generate_general_fallback(prompt, error)
    
    def _generate_treatment_comparison_fallback(self, prompt: str, error: str) -> str:
        """Generate treatment comparison fallback"""
        return f"""**Treatment Comparison Analysis (Offline Mode)**

**⚠️ Service Notice:** The AI service is temporarily unavailable. This analysis is based on general medical knowledge.

**Error Details:** {error}

**General Treatment Comparison Guidelines:**

**1. Efficacy Assessment:**
- Compare mechanisms of action
- Review clinical trial data when available
- Consider patient population differences
- Evaluate treatment response rates

**2. Safety Profile Analysis:**
- Review contraindications and warnings
- Assess side effect profiles
- Consider drug interactions
- Evaluate monitoring requirements

**3. Patient Considerations:**
- Age-specific dosing considerations
- Comorbidity management
- Pregnancy and lactation safety
- Pediatric vs adult use

**4. Evidence-Based Recommendations:**
- Consult current clinical guidelines
- Review meta-analyses and systematic reviews
- Consider individual patient factors
- Assess cost-effectiveness

**Immediate Actions:**
1. **Wait 2-3 minutes** and retry your query
2. **Manual Research:** Use PubMed, Cochrane, or UpToDate
3. **Consult Guidelines:** Check specialty-specific guidelines
4. **Review Literature:** Search for recent studies

**Alternative Resources:**
- PubMed: https://pubmed.ncbi.nlm.nih.gov/
- Cochrane Library: https://www.cochranelibrary.com/
- UpToDate: https://www.uptodate.com/
- FDA Drug Information: https://www.fda.gov/drugs

**Note:** This is a temporary service interruption. The full AI analysis will be available when service resumes."""
    
    def _generate_literature_review_fallback(self, prompt: str, error: str) -> str:
        """Generate literature review fallback"""
        return f"""**Medical Literature Review (Offline Mode)**

**⚠️ Service Notice:** The AI service is temporarily unavailable. This review is based on general medical knowledge.

**Error Details:** {error}

**Literature Review Framework:**

**1. Search Strategy:**
- Use PubMed with MeSH terms
- Include Cochrane reviews
- Search recent publications (last 5 years)
- Consider systematic reviews and meta-analyses

**2. Study Quality Assessment:**
- Evaluate study design and methodology
- Assess sample size and power
- Review statistical analysis
- Check for bias and limitations

**3. Key Findings Synthesis:**
- Identify consistent patterns across studies
- Note conflicting evidence
- Highlight significant clinical outcomes
- Consider subgroup analyses

**4. Clinical Implications:**
- Translate findings to clinical practice
- Identify gaps in current knowledge
- Suggest areas for future research
- Consider implementation barriers

**Immediate Actions:**
1. **Wait 2-3 minutes** and retry your query
2. **Manual Search:** Use PubMed with specific search terms
3. **Review Guidelines:** Check specialty-specific guidelines
4. **Consult Experts:** Reach out to colleagues or specialists

**Search Tips:**
- Use Boolean operators (AND, OR, NOT)
- Include synonyms and related terms
- Filter by publication date and study type
- Check reference lists of key papers

**Note:** This is a temporary service interruption. The full AI literature review will be available when service resumes."""
    
    def _generate_clinical_fallback(self, prompt: str, error: str) -> str:
        """Generate clinical question fallback"""
        return f"""**Clinical Question Analysis (Offline Mode)**

**⚠️ Service Notice:** The AI service is temporarily unavailable. This analysis is based on general medical knowledge.

**Error Details:** {error}

**Clinical Decision Framework:**

**1. Diagnostic Considerations:**
- Review differential diagnosis
- Consider diagnostic criteria
- Assess diagnostic test utility
- Evaluate risk stratification

**2. Treatment Options:**
- Review evidence-based treatments
- Consider patient-specific factors
- Assess treatment goals and outcomes
- Evaluate monitoring requirements

**3. Risk-Benefit Analysis:**
- Assess treatment benefits
- Review potential adverse effects
- Consider contraindications
- Evaluate drug interactions

**4. Patient-Centered Care:**
- Consider patient preferences
- Assess quality of life impact
- Review cost considerations
- Plan follow-up care

**Immediate Actions:**
1. **Wait 2-3 minutes** and retry your query
2. **Consult Guidelines:** Use specialty-specific guidelines
3. **Review Literature:** Search for recent studies
4. **Seek Consultation:** Contact specialists if needed

**Clinical Resources:**
- UpToDate: https://www.uptodate.com/
- Clinical Guidelines: Specialty-specific organizations
- PubMed: https://pubmed.ncbi.nlm.nih.gov/
- Cochrane Library: https://www.cochranelibrary.com/

**Note:** This is a temporary service interruption. The full AI clinical analysis will be available when service resumes."""
    
    def _generate_general_fallback(self, prompt: str, error: str) -> str:
        """Generate general fallback"""
        return f"""**Healthcare Research Analysis (Offline Mode)**

**⚠️ Service Notice:** The AI service is temporarily unavailable. This analysis is based on general medical knowledge.

**Error Details:** {error}

**Research Analysis Framework:**

**1. Evidence Assessment:**
- Review current medical literature
- Assess study quality and methodology
- Consider evidence hierarchy
- Evaluate clinical relevance

**2. Clinical Application:**
- Translate research to practice
- Consider patient-specific factors
- Assess implementation feasibility
- Review monitoring requirements

**3. Knowledge Gaps:**
- Identify areas needing research
- Consider unanswered questions
- Assess current limitations
- Suggest future directions

**Immediate Actions:**
1. **Wait 2-3 minutes** and retry your query
2. **Manual Research:** Use medical databases
3. **Consult Guidelines:** Review current guidelines
4. **Seek Expertise:** Contact specialists

**Research Resources:**
- PubMed: https://pubmed.ncbi.nlm.nih.gov/
- Cochrane Library: https://www.cochranelibrary.com/
- Clinical Guidelines: Various specialty organizations
- Medical Textbooks: Current editions

**Note:** This is a temporary service interruption. The full AI analysis will be available when service resumes."""

