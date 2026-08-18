import pytest
from src.agent import SMSFilteringAgent

def test_agent_message_validation():
    agent = SMSFilteringAgent()
    
    with pytest.raises(ValueError, match="SMS message cannot be empty"):
        agent.validate_message("")
        
    with pytest.raises(ValueError, match="SMS message exceeds maximum length"):
        agent.validate_message("a" * 2050)
        
    valid = agent.validate_message("  Test message  ")
    assert valid == "Test message"
