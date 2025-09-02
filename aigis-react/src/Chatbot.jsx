import React, { useEffect, useMemo, useRef, useState } from "react";
import axios from "axios";

// Composants ReactBits pour une UI moderne
const FloatingButton = ({ children, onClick, className = "", style = {}, ...rest }) => (
  <button 
    className={`floating-btn ${className}`} 
    onClick={onClick}
    style={{
      position: 'relative',
      padding: '12px 20px',
      borderRadius: '50px',
      border: 'none',
      background: 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
      color: 'white',
      cursor: 'pointer',
      fontSize: '14px',
      fontWeight: '600',
      boxShadow: '0 8px 25px rgba(102, 126, 234, 0.3)',
      transition: 'all 0.3s cubic-bezier(0.4, 0, 0.2, 1)',
      overflow: 'hidden',
      ...style,
    }}
    {...rest}
  >
    {children}
    <div className="ripple-effect" />
  </button>
);

const AnimatedCard = ({ children, delay = 0 }) => (
  <div 
    className="animated-card"
    style={{
      animation: `slideInUp 0.6s ease-out ${delay}s both`,
      transform: 'translateY(20px)',
      opacity: 0
    }}
  >
    {children}
  </div>
);

const ProgressBar = ({ progress, color = "#667eea" }) => (
  <div className="progress-container" style={{ width: '100%', height: '4px', background: 'rgba(255,255,255,0.1)', borderRadius: '2px', overflow: 'hidden' }}>
    <div 
      className="progress-bar"
      style={{
        height: '100%',
        background: color,
        width: `${progress}%`,
        transition: 'width 0.3s ease',
        borderRadius: '2px'
      }}
    />
  </div>
);

const ToggleSwitch = ({ checked, onChange, label }) => (
  <label className="toggle-switch" style={{ display: 'flex', alignItems: 'center', gap: '12px', cursor: 'pointer' }}>
    <span style={{ fontSize: '14px', color: '#edf2f7' }}>{label}</span>
    <div 
      className="switch"
      onClick={() => onChange(!checked)}
      style={{
        width: '44px',
        height: '24px',
        background: checked ? '#667eea' : 'rgba(255,255,255,0.2)',
        borderRadius: '12px',
        position: 'relative',
        transition: 'background 0.3s ease',
        cursor: 'pointer'
      }}
    >
      <div 
        className="switch-thumb"
        style={{
          width: '18px',
          height: '18px',
          background: 'white',
          borderRadius: '50%',
          position: 'absolute',
          top: '3px',
          left: checked ? '23px' : '3px',
          transition: 'left 0.3s ease',
          boxShadow: '0 2px 4px rgba(0,0,0,0.2)'
        }}
      />
    </div>
  </label>
);

const MessageBubble = ({ message, isTyping = false }) => (
  <AnimatedCard delay={0.1}>
    <div className={`message-bubble ${message.sender}`} style={{
      display: 'flex',
      alignItems: 'flex-start',
      gap: '12px',
      margin: '16px 0',
      animation: 'fadeInScale 0.4s ease-out'
    }}>
      <div className="avatar" style={{
        width: '36px',
        height: '36px',
        borderRadius: '50%',
        background: message.sender === 'user' 
          ? 'linear-gradient(135deg, #667eea, #764ba2)' 
          : 'linear-gradient(135deg, #f093fb, #f5576c)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        fontSize: '16px',
        boxShadow: '0 4px 15px rgba(0,0,0,0.2)'
      }}>
        {message.sender === "user" ? "👤" : "🤖"}
      </div>
      
      <div className="bubble-content" style={{
        flex: 1,
        maxWidth: '70%',
        background: message.sender === 'user' 
          ? 'linear-gradient(135deg, rgba(102, 126, 234, 0.15), rgba(118, 75, 162, 0.15))'
          : 'rgba(255, 255, 255, 0.08)',
        border: `1px solid ${message.sender === 'user' ? 'rgba(102, 126, 234, 0.3)' : 'rgba(255, 255, 255, 0.15)'}`,
        borderRadius: '18px',
        padding: '16px 20px',
        boxShadow: '0 8px 25px rgba(0,0,0,0.1)',
        backdropFilter: 'blur(10px)',
        position: 'relative',
        overflow: 'hidden'
      }}>
        {isTyping ? (
          <div className="typing-indicator" style={{ display: 'flex', gap: '6px', alignItems: 'center' }}>
            <div className="dot" />
            <div className="dot" />
            <div className="dot" />
          </div>
        ) : (
          <>
            {/* Afficher l'image si elle existe */}
            {message.image && (
              <div style={{ marginBottom: '12px' }}>
                <img 
                  src={message.image} 
                  alt="Image partagée" 
                  style={{
                    maxWidth: '100%',
                    maxHeight: '200px',
                    borderRadius: '8px',
                    border: '1px solid rgba(255, 255, 255, 0.2)'
                  }}
                />
              </div>
            )}
            
            <p style={{ margin: '0 0 8px 0', lineHeight: '1.6', color: '#edf2f7' }}>
              {message.text}
            </p>
            {message.at && (
              <time style={{ 
                fontSize: '12px', 
                color: '#9aa4b2',
                opacity: 0.8 
              }}>
                {new Date(message.at).toLocaleTimeString([], { 
                  hour: "2-digit", 
                  minute: "2-digit" 
                })}
              </time>
            )}
          </>
        )}
        
        {/* Effet de brillance */}
        <div className="shine" style={{
          position: 'absolute',
          top: 0,
          left: '-100%',
          width: '100%',
          height: '100%',
          background: 'linear-gradient(90deg, transparent, rgba(255,255,255,0.1), transparent)',
          animation: 'shine 2s infinite'
        }} />
      </div>
    </div>
  </AnimatedCard>
);

export default function Chatbot() {
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);
  const [isTyping, setIsTyping] = useState(false);
  const [videoEnabled, setVideoEnabled] = useState(true);
  const [isConnected, setIsConnected] = useState(true);
  const [typingProgress, setTypingProgress] = useState(0);
  
  // Nouvelles états pour les fonctionnalités
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [chatHistory, setChatHistory] = useState([]);
  const [currentChatId, setCurrentChatId] = useState(null);
  const [selectedImage, setSelectedImage] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);

  const listRef = useRef(null);
  const inputRef = useRef(null);
  const fileInputRef = useRef(null);

  const backgroundVideoUrl = useMemo(
    () => "https://videos.pexels.com/video-files/1998439/1998439-hd_1920_1080_30fps.mp4",
    []
  );

  // Effet de parallaxe avancé
  useEffect(() => {
    const move = (e) => {
      const x = (e.clientX / window.innerWidth - 0.5) * 2;
      const y = (e.clientY / window.innerHeight - 0.5) * 2;
      
      document.documentElement.style.setProperty("--tilt-x", `${y * 8}deg`);
      document.documentElement.style.setProperty("--tilt-y", `${-x * 8}deg`);
      document.documentElement.style.setProperty("--glow-x", `${e.clientX}px`);
      document.documentElement.style.setProperty("--glow-y", `${e.clientY}px`);
      
      // Effet de profondeur pour les cartes
      const cards = document.querySelectorAll('.animated-card');
      cards.forEach((card, index) => {
        const depth = (index + 1) * 0.1;
        card.style.transform = `translateZ(${depth * 20}px) rotateX(${y * depth}deg) rotateY(${-x * depth}deg)`;
      });
    };
    
    window.addEventListener("mousemove", move);
    return () => window.removeEventListener("mousemove", move);
  }, []);

  // Auto-scroll avec animation fluide
  useEffect(() => {
    if (!listRef.current) return;
    const scrollToBottom = () => {
      listRef.current.scrollTo({ 
        top: listRef.current.scrollHeight, 
        behavior: "smooth" 
      });
    };
    
    const timeoutId = setTimeout(scrollToBottom, 100);
    return () => clearTimeout(timeoutId);
  }, [messages, isTyping]);

  // Animation de frappe
  useEffect(() => {
    if (isTyping) {
      setTypingProgress(0);
      const interval = setInterval(() => {
        setTypingProgress(prev => {
          if (prev >= 100) {
            clearInterval(interval);
            return 100;
          }
          return prev + Math.random() * 15;
        });
      }, 200);
      
      return () => clearInterval(interval);
    }
  }, [isTyping]);

  // Charger l'historique des chats au démarrage
  useEffect(() => {
    const saved = localStorage.getItem('aigis-chat-history');
    if (saved) {
      try {
        const parsed = JSON.parse(saved);
        setChatHistory(parsed);
        if (parsed.length > 0) {
          setCurrentChatId(parsed[0].id);
          setMessages(parsed[0].messages || []);
        } else {
          createNewChat();
        }
      } catch (e) {
        console.error('Historique invalide, réinitialisation...', e);
        createNewChat();
      }
    } else {
      createNewChat();
    }
  }, []);

  // Sauvegarder l'historique quand il change
  useEffect(() => {
    if (chatHistory.length > 0) {
      localStorage.setItem('aigis-chat-history', JSON.stringify(chatHistory));
    }
  }, [chatHistory]);

  // Créer un nouveau chat (utilise un updater pour éviter les états obsolètes)
  const createNewChat = () => {
    setChatHistory(prev => {
      const newChat = {
        id: Date.now().toString(),
        title: `Nouveau chat ${prev.length + 1}`,
        messages: [],
        createdAt: new Date(),
        updatedAt: new Date()
      };
      setCurrentChatId(newChat.id);
      setMessages([]);
      return [newChat, ...prev];
    });
  };

  // Changer de chat
  const switchChat = (chatId) => {
    const chat = chatHistory.find(c => c.id === chatId);
    if (chat) {
      setCurrentChatId(chatId);
      setMessages(chat.messages);
      setSidebarOpen(false);
    }
  };

  // Mettre à jour le titre du chat
  const updateChatTitle = (chatId, newTitle) => {
    setChatHistory(prev => 
      prev.map(chat => 
        chat.id === chatId 
          ? { ...chat, title: newTitle, updatedAt: new Date() }
          : chat
      )
    );
  };

  // Supprimer un chat (corrigé pour éviter l'usage d'un état obsolète)
  const deleteChat = (chatId) => {
    const newList = chatHistory.filter(chat => chat.id !== chatId);
    setChatHistory(newList);

    if (currentChatId === chatId) {
      if (newList.length > 0) {
        const nextChat = newList[0];
        setCurrentChatId(nextChat.id);
        setMessages(nextChat.messages || []);
      } else {
        createNewChat();
      }
    }
  };

  // Gérer la sélection d'image
  const handleImageSelect = (event) => {
    const file = event.target.files[0];
    if (file && file.type.startsWith('image/')) {
      setSelectedImage(file);
      
      // Créer un aperçu
      const reader = new FileReader();
      reader.onload = (e) => setImagePreview(e.target.result);
      reader.readAsDataURL(file);
    }
  };

  // Supprimer l'image sélectionnée
  const removeSelectedImage = () => {
    setSelectedImage(null);
    setImagePreview(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const formatPathologies = (pathologies) => {
    if (!pathologies || Object.keys(pathologies).length === 0) return "";
    return "Pathologies détectées :\n" + Object.entries(pathologies)
      .map(([path, conf]) => `- ${path}: Confiance ${conf.toFixed(2)}`)
      .join("\n");
  };

  const sendQuestion = async () => {
    if (!question.trim() && !selectedImage) return;
  
    const userMessage = { 
      sender: "user", 
      text: question, 
      image: selectedImage ? imagePreview : null,
      at: new Date() 
    };
    
    setMessages((prev) => [...prev, userMessage]);
    setQuestion("");
    setIsTyping(true);
    setTypingProgress(0);
  
    // Focus sur l'input après envoi
    setTimeout(() => inputRef.current?.focus(), 100);
  
    try {
      let response;
      
      if (selectedImage) {
        const formData = new FormData();
        const questionText = question.trim() || "Analyse cette image avec ResNet50 et propose des solutions via Gemma3.";
        formData.append('question', questionText);
        formData.append('image', selectedImage);
        
        response = await axios.post("http://127.0.0.1:8000/ask", formData, {
          headers: {
            'Content-Type': 'multipart/form-data',
          },
          validateStatus: function (status) {
            return status < 500;
          }
        });
      } else {
        response = await axios.post("http://127.0.0.1:8000/ask", { question: question.trim() });
      }
      
      if (response.status === 422) {
        const errorDetail = response.data?.detail;
        let errorMessage = "Données invalides envoyées au serveur";
        
        if (errorDetail) {
          if (typeof errorDetail === 'string') {
            errorMessage = errorDetail;
          } else if (Array.isArray(errorDetail)) {
            errorMessage = errorDetail.map(err => err.msg || err.message || 'Erreur de validation').join(', ');
          } else if (typeof errorDetail === 'object') {
            errorMessage = errorDetail.message || errorDetail.msg || 'Erreur de validation';
          }
        }
        
        throw new Error(errorMessage);
      }
      
      const { answer, detected_pathologies } = response?.data ?? { answer: "Réponse reçue.", detected_pathologies: {} };
      const formattedPathologies = formatPathologies(detected_pathologies);
      const botMessage = { 
        sender: "bot", 
        text: formattedPathologies ? `${formattedPathologies}\n\n${answer}` : answer, 
        at: new Date() 
      };
  
      // Mettre à jour les messages ET l'historique
      setMessages(prev => {
        const newList = [...prev, botMessage];
        setChatHistory(hPrev => 
          hPrev.map(chat => 
            chat.id === currentChatId 
              ? { 
                  ...chat, 
                  messages: newList, 
                  title: (question && question.trim()) ? question : "Analyse d'image",
                  updatedAt: new Date() 
                }
              : chat
          )
        );
        return newList;
      });
      
      // Réinitialiser l'image
      removeSelectedImage();
      
    } catch (error) {
      console.error('Erreur lors de l\'envoi:', error);
      
      let errorText = "❌ Erreur de connexion au serveur.";
      
      if (error.response?.status === 422) {
        errorText = `❌ Erreur de validation: ${error.message}`;
      } else if (error.message && error.message !== "Aucune donnée valide à envoyer") {
        errorText = `❌ Erreur: ${error.message}`;
      }
      
      setMessages((prev) => [
        ...prev,
        { sender: "bot", text: errorText, at: new Date() }
      ]);
      setIsConnected(false);
    } finally {
      setIsTyping(false);
      setTypingProgress(0);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendQuestion();
    }
  };

  return (
    <div className="civbil-root">
      {/* Vidéo de fond avec overlay amélioré */}
      <video
        className={`bg-video ${videoEnabled ? "on" : "off"}`}
        autoPlay
        loop
        muted
        playsInline
        onError={() => setVideoEnabled(false)}
      >
        <source src={backgroundVideoUrl} type="video/mp4" />
      </video>

      {/* Effets de fond améliorés */}
      <div className="bg-gradient" />
      <div className="bg-grid" />
      <div className="bg-orb orb-1" />
      <div className="bg-orb orb-2" />
      <div className="bg-orb orb-3" />
      <div className="bg-noise" />
      
      {/* Particules flottantes */}
      <div className="floating-particles">
        {[...Array(20)].map((_, i) => (
          <div
            key={i}
            className="particle"
            style={{
              position: 'fixed',
              width: '2px',
              height: '2px',
              background: 'rgba(255,255,255,0.6)',
              borderRadius: '50%',
              left: `${Math.random() * 100}%`,
              top: `${Math.random() * 100}%`,
              animation: `float ${5 + Math.random() * 10}s infinite ease-in-out`,
              animationDelay: `${Math.random() * 5}s`
            }}
          />
        ))}
      </div>

      <main className="chat-shell" role="main" aria-label="Chat UI">
        {/* Header avec design moderne */}
        <AnimatedCard delay={0.1}>
          <header className="chat-header" style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            background: 'rgba(255, 255, 255, 0.1)',
            border: '1px solid rgba(255, 255, 255, 0.2)',
            borderRadius: '24px',
            padding: '20px 24px',
            backdropFilter: 'blur(20px)',
            boxShadow: '0 20px 40px rgba(0,0,0,0.3)',
            transform: 'perspective(1000px) rotateX(var(--tilt-x, 0)) rotateY(var(--tilt-y, 0))',
            transition: 'transform 0.3s ease'
          }}>
            <div className="brand" style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
              {/* Bouton sidebar */}
              <button
                onClick={() => setSidebarOpen(!sidebarOpen)}
                style={{
                  background: 'rgba(255, 255, 255, 0.1)',
                  border: '1px solid rgba(255, 255, 255, 0.2)',
                  borderRadius: '12px',
                  padding: '8px',
                  cursor: 'pointer',
                  color: '#edf2f7',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  transition: 'all 0.3s ease'
                }}
              >
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
                  <path d="M3 12h18M3 6h18M3 18h18" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
                </svg>
              </button>
              
              <div className="brand-mark" style={{
                width: '20px',
                height: '20px',
                borderRadius: '6px',
                background: 'linear-gradient(135deg, #667eea, #764ba2)',
                boxShadow: '0 0 30px rgba(102, 126, 234, 0.6)',
                animation: 'pulse 2s infinite'
              }} />
              <div className="brand-text">
                <h1 style={{ 
                  margin: 0, 
                  fontSize: '18px', 
                  fontWeight: '700', 
                  background: 'linear-gradient(135deg, #667eea, #764ba2)',
                  WebkitBackgroundClip: 'text',
                  WebkitTextFillColor: 'transparent',
                  letterSpacing: '0.5px'
                }}>
                  AIGIS CIVIL
                </h1>
                <span style={{ 
                  display: 'block', 
                  marginTop: '4px', 
                  fontSize: '12px', 
                  color: '#9aa4b2',
                  opacity: 0.8
                }}>
                  Ingénierie. Harmonie. Modernité.
                </span>
              </div>
            </div>
            
            <div className="header-actions" style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
              <ToggleSwitch
                checked={videoEnabled}
                onChange={setVideoEnabled}
                label="Fond vidéo"
              />
              
              <div className="connection-status" style={{
                display: 'flex',
                alignItems: 'center',
                gap: '8px',
                padding: '8px 12px',
                borderRadius: '20px',
                background: isConnected ? 'rgba(34, 197, 94, 0.2)' : 'rgba(239, 68, 68, 0.2)',
                border: `1px solid ${isConnected ? 'rgba(34, 197, 94, 0.4)' : 'rgba(239, 68, 68, 0.4)'}`,
                color: isConnected ? '#22c55e' : '#ef4444',
                fontSize: '12px',
                fontWeight: '500'
              }}>
                <div style={{
                  width: '8px',
                  height: '8px',
                  borderRadius: '50%',
                  background: isConnected ? '#22c55e' : '#ef4444',
                  animation: isConnected ? 'pulse 2s infinite' : 'none'
                }} />
                {isConnected ? 'Connecté' : 'Déconnecté'}
              </div>
            </div>
          </header>
        </AnimatedCard>

        {/* Sidebar pour l'historique des chats */}
        {sidebarOpen && (
          <AnimatedCard delay={0.1}>
            <div className="chat-sidebar" style={{
              position: 'fixed',
              top: '100px',
              left: '20px',
              width: '300px',
              maxHeight: 'calc(100vh - 140px)',
              background: 'rgba(255, 255, 255, 0.1)',
              border: '1px solid rgba(255, 255, 255, 0.2)',
              borderRadius: '24px',
              backdropFilter: 'blur(20px)',
              boxShadow: '0 20px 40px rgba(0,0,0,0.3)',
              zIndex: 1000,
              overflow: 'hidden',
              display: 'flex',
              flexDirection: 'column'
            }}>
              {/* Header de la sidebar */}
              <div style={{
                padding: '20px',
                borderBottom: '1px solid rgba(255, 255, 255, 0.1)',
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center'
              }}>
                <h3 style={{ margin: 0, color: '#edf2f7', fontSize: '16px' }}>Historique des chats</h3>
                <button
                  onClick={createNewChat}
                  style={{
                    background: 'linear-gradient(135deg, #667eea, #764ba2)',
                    border: 'none',
                    borderRadius: '8px',
                    padding: '8px 12px',
                    color: 'white',
                    cursor: 'pointer',
                    fontSize: '12px',
                    fontWeight: '500'
                  }}
                >
                  + Nouveau
                </button>
              </div>
              
              {/* Liste des chats */}
              <div style={{ flex: 1, overflow: 'auto', padding: '16px' }}>
                {chatHistory.map((chat) => (
                  <div
                    key={chat.id}
                    onClick={() => switchChat(chat.id)}
                    style={{
                      padding: '12px 16px',
                      margin: '8px 0',
                      background: currentChatId === chat.id 
                        ? 'rgba(102, 126, 234, 0.2)' 
                        : 'rgba(255, 255, 255, 0.05)',
                      border: currentChatId === chat.id 
                        ? '1px solid rgba(102, 126, 234, 0.4)' 
                        : '1px solid rgba(255, 255, 255, 0.1)',
                      borderRadius: '12px',
                      cursor: 'pointer',
                      transition: 'all 0.3s ease',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center'
                    }}
                  >
                    <div style={{ flex: 1 }}>
                      <div style={{ 
                        color: '#edf2f7', 
                        fontSize: '14px', 
                        fontWeight: '500',
                        marginBottom: '4px'
                      }}>
                        {chat.title}
                      </div>
                      <div style={{ 
                        color: '#9aa4b2', 
                        fontSize: '12px' 
                      }}>
                        {new Date(chat.updatedAt).toLocaleDateString()}
                      </div>
                    </div>
                    
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        deleteChat(chat.id);
                      }}
                      style={{
                        background: 'rgba(239, 68, 68, 0.2)',
                        border: '1px solid rgba(239, 68, 68, 0.4)',
                        borderRadius: '6px',
                        padding: '4px 8px',
                        color: '#ef4444',
                        cursor: 'pointer',
                        fontSize: '10px'
                      }}
                    >
                      ×
                    </button>
                  </div>
                ))}
              </div>
            </div>
          </AnimatedCard>
        )}

        {/* Panel de chat principal */}
        <section className="chat-panel" style={{
          display: 'grid',
          gridTemplateRows: '1fr auto',
          gap: '20px',
          maxWidth: '1200px',
          width: '100%',
          margin: '0 auto',
          marginLeft: sidebarOpen ? '340px' : '0',
          transition: 'margin-left 0.3s ease'
        }}>
          {/* Liste des messages avec scroll amélioré */}
          <div 
            className="message-list" 
            ref={listRef}
            style={{
              position: 'relative',
              overflow: 'auto',
              padding: '24px',
              background: 'rgba(255, 255, 255, 0.08)',
              border: '1px solid rgba(255, 255, 255, 0.15)',
              borderRadius: '24px',
              backdropFilter: 'blur(20px)',
              boxShadow: '0 20px 40px rgba(0,0,0,0.3)',
              minHeight: '400px',
              scrollbarWidth: 'thin',
              scrollbarColor: 'rgba(255,255,255,0.3) transparent'
            }}
          >
            {messages.length === 0 && (
              <div className="welcome-message" style={{
                textAlign: 'center',
                padding: '60px 20px',
                color: '#9aa4b2',
                opacity: 0.7
              }}>
                <div style={{ fontSize: '48px', marginBottom: '16px' }}>🤖</div>
                <h3 style={{ margin: '0 0 8px 0', color: '#edf2f7' }}>
                  Bienvenue sur AIGIS CIVIL
                </h3>
                <p style={{ margin: 0, fontSize: '14px' }}>
                  Posez votre question et découvrez l'ingénierie de demain
                </p>
              </div>
            )}

            {messages.map((m, idx) => (
              <MessageBubble key={idx} message={m} />
            ))}

            {isTyping && (
              <div className="typing-container" style={{ marginTop: '16px' }}>
                <MessageBubble 
                  message={{ sender: "bot", text: "" }} 
                  isTyping={true} 
                />
                <ProgressBar progress={typingProgress} color="#667eea" />
              </div>
            )}
          </div>

          {/* Zone de saisie moderne avec bouton image */}
          <AnimatedCard delay={0.2}>
            <div className="composer" style={{
              position: 'sticky',
              bottom: '0',
              display: 'grid',
              gridTemplateColumns: 'auto 1fr auto',
              gap: '16px',
              padding: '20px',
              background: 'rgba(255, 255, 255, 0.1)',
              border: '1px solid rgba(255, 255, 255, 0.2)',
              borderRadius: '24px',
              backdropFilter: 'blur(20px)',
              boxShadow: '0 20px 40px rgba(0,0,0,0.3)'
            }}>
              {/* Bouton pour ajouter une image */}
              <button
                onClick={() => fileInputRef.current?.click()}
                style={{
                  background: 'rgba(255, 255, 255, 0.1)',
                  border: '1px solid rgba(255, 255, 255, 0.2)',
                  borderRadius: '12px',
                  padding: '12px',
                  cursor: 'pointer',
                  color: '#edf2f7',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  transition: 'all 0.3s ease'
                }}
                title="Ajouter une image"
              >
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
                  <path d="M21 19V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2zM8.5 13.5l2.5 3.01L14.5 12l4.5 6H5l3.5-4.5z" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
                </svg>
              </button>
              
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                onChange={handleImageSelect}
                style={{ display: 'none' }}
              />

              <div className="field" style={{ position: 'relative' }}>
                {/* Aperçu de l'image sélectionnée */}
                {imagePreview && (
                  <div style={{
                    position: 'absolute',
                    bottom: '100%',
                    left: '0',
                    marginBottom: '8px',
                    background: 'rgba(0, 0, 0, 0.8)',
                    borderRadius: '8px',
                    padding: '8px',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '8px'
                  }}>
                    <img 
                      src={imagePreview} 
                      alt="Aperçu" 
                      style={{
                        width: '40px',
                        height: '40px',
                        objectFit: 'cover',
                        borderRadius: '4px'
                      }}
                    />
                    <button
                      onClick={removeSelectedImage}
                      style={{
                        background: 'rgba(239, 68, 68, 0.8)',
                        border: 'none',
                        borderRadius: '4px',
                        padding: '4px 8px',
                        color: 'white',
                        cursor: 'pointer',
                        fontSize: '12px'
                      }}
                    >
                      Supprimer
                    </button>
                  </div>
                )}
                
                <input
                  ref={inputRef}
                  type="text"
                  placeholder={selectedImage ? "Décrivez l'image ou laissez vide pour l'analyse..." : "Posez votre question..."}
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={handleKeyDown}
                  aria-label="Zone de saisie du message"
                  style={{
                    width: '100%',
                    padding: '16px 20px',
                    background: 'rgba(255,255,255,0.08)',
                    color: '#edf2f7',
                    border: '1px solid rgba(255,255,255,0.2)',
                    borderRadius: '16px',
                    outline: 'none',
                    fontSize: '16px',
                    transition: 'all 0.3s ease',
                    backdropFilter: 'blur(10px)'
                  }}
                />
                <div className="input-glow" style={{
                  position: 'absolute',
                  inset: '-2px',
                  borderRadius: '18px',
                  background: 'radial-gradient(150px 150px at var(--glow-x, 50%) var(--glow-y, 50%), rgba(102, 126, 234, 0.3), transparent 60%)',
                  opacity: 0,
                  transition: 'opacity 0.3s ease',
                  pointerEvents: 'none',
                  zIndex: -1
                }} />
              </div>
              
              <FloatingButton 
                onClick={sendQuestion}
                className="send-btn"
                style={{
                  background: 'linear-gradient(135deg, #667eea, #764ba2)',
                  padding: '16px 24px',
                  borderRadius: '16px',
                  fontSize: '16px'
                }}
              >
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" style={{ marginRight: '8px' }}>
                  <path d="M21.44 11.05L4.87 3.18C3.24 2.39 1.41 3.7 1.86 5.47L3.4 11.52C3.54 12.07 3.54 12.66 3.4 13.21L1.86 19.26C1.41 21.03 3.24 22.34 4.87 21.55L21.44 13.68C22.98 12.92 22.98 11.08 21.44 10.32V10.32Z" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                Envoyer
              </FloatingButton>
            </div>
          </AnimatedCard>
        </section>
      </main>

      <style>{`
        :root {
          --bg-1: #0b0f17;
          --bg-2: #0f1824;
          --accent: #667eea;
          --accent-2: #764ba2;
          --text: #edf2f7;
          --muted: #9aa4b2;
          --glass: rgba(255, 255, 255, 0.08);
          --glass-border: rgba(255, 255, 255, 0.18);
          --shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
        }

        * { box-sizing: border-box; }
        html, body, #root { height: 100%; }
        body { 
          margin: 0; 
          background: linear-gradient(135deg, var(--bg-1), var(--bg-2)); 
          color: var(--text); 
          font-family: 'Inter', ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
          overflow-x: hidden;
        }

        .civbil-root { position: relative; min-height: 100vh; overflow: hidden; }

        /* Vidéo de fond améliorée */
        .bg-video { 
          position: fixed; 
          inset: 0; 
          width: 100%; 
          height: 100%; 
          object-fit: cover; 
          filter: saturate(1.3) contrast(1.1) brightness(0.7); 
          opacity: 0; 
          transition: opacity 1s ease; 
        }
        .bg-video.on { opacity: 0.5; }
        .bg-video.off { opacity: 0; }

        /* Effets de fond améliorés */
        .bg-gradient { 
          position: fixed; 
          inset: -10% -10% -10% -10%; 
          background: 
            radial-gradient(1500px 1000px at var(--glow-x, 50%) var(--glow-y, 50%), rgba(102,126,234,0.25), transparent 60%), 
            linear-gradient(120deg, rgba(118,75,162,0.2), rgba(102,126,234,0.15)); 
          animation: gradientShift 25s ease-in-out infinite alternate; 
          mix-blend-mode: screen; 
        }

        .bg-grid { 
          position: fixed; 
          inset: 0; 
          background-image: 
            linear-gradient(rgba(255,255,255,0.08) 1px, transparent 1px), 
            linear-gradient(90deg, rgba(255,255,255,0.08) 1px, transparent 1px); 
          background-size: 40px 40px, 40px 40px; 
          mask-image: radial-gradient(ellipse at 60% 40%, rgba(0,0,0,0.9), rgba(0,0,0,0.1) 60%, transparent 70%); 
          pointer-events: none; 
        }

        .bg-orb { 
          position: fixed; 
          width: 70vmin; 
          height: 70vmin; 
          border-radius: 50%; 
          filter: blur(50px) saturate(130%); 
          opacity: 0.4; 
          mix-blend-mode: screen; 
        }
        .orb-1 { 
          top: -15%; 
          left: -15%; 
          background: radial-gradient(circle at 30% 30%, #667eea, transparent 60%); 
          animation: float 20s ease-in-out infinite; 
        }
        .orb-2 { 
          bottom: -15%; 
          right: -10%; 
          background: radial-gradient(circle at 70% 70%, #764ba2, transparent 60%); 
          animation: float 25s ease-in-out infinite reverse; 
        }
        .orb-3 { 
          top: 60%; 
          left: 65%; 
          background: radial-gradient(circle at 50% 50%, #f093fb, transparent 60%); 
          animation: float 30s ease-in-out infinite; 
        }

        .bg-noise { 
          position: fixed; 
          inset: -100px; 
          background-image: url('data:image/svg+xml;utf8,<?xml version="1.0" encoding="UTF-8"?><svg xmlns="http://www.w3.org/2000/svg" width="140" height="140" viewBox="0 0 140 140"><filter id="n"><feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="2" stitchTiles="stitch"/></filter><rect width="100%" height="100%" filter="url(%23n)" opacity="0.04"/></svg>'); 
          opacity: 0.7; 
          pointer-events: none; 
          mix-blend-mode: soft-light; 
        }

        /* Particules flottantes */
        .floating-particles {
          position: fixed;
          inset: 0;
          pointer-events: none;
          z-index: 0;
        }

        /* Animations améliorées */
        @keyframes slideInUp { 
          from { 
            opacity: 0; 
            transform: translateY(30px) scale(0.95); 
          } 
          to { 
            opacity: 1; 
            transform: translateY(0) scale(1); 
          } 
        }

        @keyframes fadeInScale { 
          from { 
            opacity: 0; 
            transform: scale(0.9); 
          } 
          to { 
            opacity: 1; 
            transform: scale(1); 
          } 
        }

        @keyframes bounce { 
          0%, 80%, 100% { 
            transform: translateY(0); 
            opacity: 0.6; 
          } 
          40% { 
            transform: translateY(-8px); 
            opacity: 1; 
          } 
        }

        @keyframes float { 
          0% { transform: translate3d(0,0,0) scale(1); } 
          50% { transform: translate3d(3%, -4%, 0) scale(1.08); } 
          100% { transform: translate3d(0,0,0) scale(1); } 
        }

        @keyframes gradientShift { 
          0% { filter: hue-rotate(0deg) saturate(1); } 
          100% { filter: hue-rotate(25deg) saturate(1.1); } 
        }

        @keyframes pulse { 
          0%, 100% { opacity: 1; } 
          50% { opacity: 0.7; } 
        }

        @keyframes shine { 
          0% { left: -100%; } 
          100% { left: 100%; } 
        }

        /* Scrollbar personnalisée */
        .message-list::-webkit-scrollbar {
          width: 8px;
        }
        
        .message-list::-webkit-scrollbar-track {
          background: rgba(255,255,255,0.05);
          border-radius: 4px;
        }
        
        .message-list::-webkit-scrollbar-thumb {
          background: rgba(255,255,255,0.2);
          border-radius: 4px;
        }
        
        .message-list::-webkit-scrollbar-thumb:hover {
          background: rgba(255,255,255,0.3);
        }

        /* Effets de focus améliorés */
        .field input:focus {
          border-color: rgba(102, 126, 234, 0.6);
          box-shadow: 0 0 0 4px rgba(102, 126, 234, 0.15);
          transform: translateY(-1px);
        }

        .field input:focus + .input-glow {
          opacity: 1;
        }

        /* Bouton flottant avec effet de ripple */
        .floating-btn:hover {
          transform: translateY(-2px);
          box-shadow: 0 12px 35px rgba(102, 126, 234, 0.4);
        }

        .floating-btn:active {
          transform: translateY(0);
        }

        /* Responsive design amélioré */
        @media (max-width: 768px) {
          .chat-panel { max-width: 100%; }
          .message-bubble .bubble-content { max-width: 85%; }
          .chat-shell { padding: 16px 12px; }
          .chat-header { padding: 16px 20px; }
          .composer { padding: 16px; }
          .brand-text h1 { font-size: 16px; }
        }

        @media (max-width: 480px) {
          .header-actions { flex-direction: column; gap: 12px; }
          .brand { flex-direction: column; text-align: center; gap: 12px; }
        }

        /* Réduction des animations pour les utilisateurs préférant moins de mouvement */
        @media (prefers-reduced-motion: reduce) {
          .bg-video, .bg-gradient, .bg-orb, .particle, .floating-btn, .shine { 
            animation: none !important; 
            transition: none !important; 
          }
        }

        /* Transitions fluides pour tous les éléments */
        * {
          transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
        }

        /* Effet de profondeur pour les cartes */
        .animated-card {
          transform-style: preserve-3d;
          transition: transform 0.3s ease;
        }

        /* Amélioration de l'accessibilité */
        .message-bubble:focus-within {
          outline: 2px solid rgba(102, 126, 234, 0.5);
          outline-offset: 4px;
        }

        /* Indicateur de frappe amélioré */
        .typing-indicator .dot { 
          width: 8px; height: 8px; border-radius: 50%; background: #667eea; 
          animation: bounce 1.4s infinite ease-in-out; 
        }
        .typing-indicator .dot:nth-child(2) { animation-delay: 0.2s; }
        .typing-indicator .dot:nth-child(3) { animation-delay: 0.4s; }
      `}</style>
    </div>
  );
}