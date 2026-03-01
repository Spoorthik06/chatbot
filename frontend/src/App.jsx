import { useState, useEffect, useRef } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import 'katex/dist/katex.min.css';
import './App.css';

const API_BASE_URL = 'http://localhost:8000/api';

function App() {
  const [conversations, setConversations] = useState([]);
  const [currentConversationId, setCurrentConversationId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [inputMessage, setInputMessage] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [showHistory, setShowHistory] = useState(false);
  const [modelError, setModelError] = useState(null);
  const messagesEndRef = useRef(null);

  // Fetch conversations on mount
  useEffect(() => {
    fetchConversations();
  }, []);

  // Fetch messages when conversation changes
  useEffect(() => {
    if (currentConversationId) {
      fetchMessages(currentConversationId);
    } else {
      setMessages([]);
    }
  }, [currentConversationId]);

  // Auto-scroll to bottom
  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  const fetchConversations = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/conversations/`);
      if (response.ok) {
        const data = await response.json();
        setConversations(data);
      }
    } catch (error) {
      console.error('Error fetching conversations:', error);
    }
  };

  const fetchMessages = async (conversationId) => {
    try {
      const response = await fetch(`${API_BASE_URL}/conversations/${conversationId}/messages/`);
      if (response.ok) {
        const data = await response.json();
        setMessages(data);
      }
    } catch (error) {
      console.error('Error fetching messages:', error);
    }
  };

  const sendMessage = async () => {
    if (!inputMessage.trim() || isLoading) return;

    const userMessage = inputMessage.trim();
    setInputMessage('');
    setIsLoading(true);

    // Optimistically add user message
    const tempUserMessage = {
      role: 'user',
      content: { text: userMessage },
      created_at: new Date().toISOString()
    };
    setMessages(prev => [...prev, tempUserMessage]);

    try {
      const response = await fetch(`${API_BASE_URL}/chat/`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          message: userMessage,
          conversation_id: currentConversationId
        })
      });

      if (response.ok) {
        const data = await response.json();
        setModelError(null); // clear any previous error

        // Update conversation ID if new conversation
        if (!currentConversationId) {
          setCurrentConversationId(data.conversation_id);
          fetchConversations(); // Refresh conversation list
        }

        // Check if reply contains an error from the model
        const replyText = data.reply || '';
        if (replyText.toLowerCase().startsWith('error communicating')) {
          setModelError('⚠️ Model not working');
          setMessages(prev => prev.slice(0, -1)); // remove optimistic msg
        } else {
          // Add bot response
          const assistantMessage = {
            role: 'assistant',
            content: { text: replyText },
            created_at: new Date().toISOString()
          };
          setMessages(prev => [...prev, assistantMessage]);
        }
      } else {
        setModelError('⚠️ Model not working. Server returned an error.');
        setMessages(prev => prev.slice(0, -1));
      }
    } catch (error) {
      console.error('Error sending message:', error);
      setModelError('⚠️ Model not working. Could not connect to server.');
      setMessages(prev => prev.slice(0, -1));
    } finally {
      setIsLoading(false);
    }
  };

  const startNewChat = () => {
    setCurrentConversationId(null);
    setMessages([]);
    setShowHistory(false);
  };

  const selectConversation = (conversationId) => {
    setCurrentConversationId(conversationId);
    setShowHistory(false);
  };

  const formatTime = (timestamp) => {
    const date = new Date(timestamp);
    return date.toLocaleTimeString('en-US', { 
      hour: '2-digit', 
      minute: '2-digit' 
    });
  };

  const formatDate = (timestamp) => {
    const date = new Date(timestamp);
    const today = new Date();
    const yesterday = new Date(today);
    yesterday.setDate(yesterday.getDate() - 1);

    if (date.toDateString() === today.toDateString()) {
      return 'Today';
    } else if (date.toDateString() === yesterday.toDateString()) {
      return 'Yesterday';
    } else {
      return date.toLocaleDateString('en-US', { 
        month: 'short', 
        day: 'numeric' 
      });
    }
  };

  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  return (
    <div className="app">
      {/* Sidebar */}
      <aside className={`sidebar ${showHistory ? 'show' : ''}`}>
        <div className="sidebar-header">
          <h2 className="sidebar-title gradient-text">Chat History</h2>
          <button 
            className="close-sidebar-btn"
            onClick={() => setShowHistory(false)}
          >
            ✕
          </button>
        </div>
        
        <button className="new-chat-btn" onClick={startNewChat}>
          <span className="btn-icon">➕</span>
          New Chat
        </button>

        <div className="conversations-list">
          {conversations.length === 0 ? (
            <p className="empty-state">No conversations yet</p>
          ) : (
            conversations.map((conv) => (
              <button
                key={conv.id}
                className={`conversation-item ${currentConversationId === conv.id ? 'active' : ''}`}
                onClick={() => selectConversation(conv.id)}
              >
                <div className="conversation-icon">💬</div>
                <div className="conversation-info">
                  <span className="conversation-title">
                    Conversation #{conv.id}
                  </span>
                  <span className="conversation-date">
                    {formatDate(conv.updated_at)}
                  </span>
                </div>
              </button>
            ))
          )}
        </div>
      </aside>

      {/* Main Chat Area */}
      <main className="main-content">
        {/* Header */}
        <header className="chat-header">
          <button 
            className="menu-btn"
            onClick={() => setShowHistory(true)}
          >
            ☰
          </button>
          <h1 className="chat-title">
            <span className="gradient-text">AI Assistant</span>
          </h1>
          <div className="header-actions">
            <button className="icon-btn" onClick={startNewChat}>
              ➕
            </button>
          </div>
        </header>

        {/* Messages Area */}
        <div className="messages-container">
          {messages.length === 0 ? (
            <div className="welcome-screen">
              <div className="welcome-icon">🤖</div>
              <h2 className="welcome-title gradient-text">
                Welcome to AI Assistant
              </h2>
              <p className="welcome-subtitle">
                Start a conversation and let me help you with anything!
              </p>
              <div className="example-prompts">
                <button 
                  className="example-prompt"
                  onClick={() => setInputMessage("What can you help me with?")}
                >
                  What can you help me with?
                </button>
                <button 
                  className="example-prompt"
                  onClick={() => setInputMessage("Tell me a fun fact")}
                >
                  Tell me a fun fact
                </button>
                <button 
                  className="example-prompt"
                  onClick={() => setInputMessage("Help me brainstorm ideas")}
                >
                  Help me brainstorm ideas
                </button>
              </div>
            </div>
          ) : (
            <div className="messages-list">
              {messages.map((msg, index) => (
                <div 
                  key={index} 
                  className={`message ${msg.role} fade-in`}
                >
                  <div className="message-avatar">
                    {msg.role === 'user' ? '👤' : '🤖'}
                  </div>
                  <div className="message-content">
                    <div className="message-text">
                      {msg.role === 'assistant' ? (
                        <ReactMarkdown
                          remarkPlugins={[remarkMath]}
                          rehypePlugins={[rehypeKatex]}
                        >
                          {msg.content.text}
                        </ReactMarkdown>
                      ) : (
                        msg.content.text
                      )}
                    </div>
                    <span className="message-time">
                      {formatTime(msg.created_at)}
                    </span>
                  </div>
                </div>
              ))}
              {isLoading && (
                <div className="message assistant fade-in">
                  <div className="message-avatar">🤖</div>
                  <div className="message-content">
                    <div className="typing-indicator">
                      <span></span>
                      <span></span>
                      <span></span>
                    </div>
                  </div>
                </div>
              )}
              <div ref={messagesEndRef} />
            </div>
          )}
        </div>

        {/* Error Banner */}
        {modelError && (
          <div className="error-banner">
            <span>{modelError}</span>
            <button className="error-close" onClick={() => setModelError(null)}>✕</button>
          </div>
        )}

        {/* Input Area */}
        <div className="input-container">
          <div className="input-wrapper">
            <textarea
              className="message-input"
              placeholder="Type your message..."
              value={inputMessage}
              onChange={(e) => setInputMessage(e.target.value)}
              onKeyPress={handleKeyPress}
              rows="1"
              disabled={isLoading}
            />
            <button 
              className="send-btn"
              onClick={sendMessage}
              disabled={!inputMessage.trim() || isLoading}
            >
              <span className="send-icon">✈️</span>
            </button>
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
