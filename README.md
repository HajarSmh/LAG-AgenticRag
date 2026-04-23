#  Agentic RAG & LangGraph Workflows

##  Description

Projet explorant la création d’agents intelligents avec **LangChain** et **LangGraph**, en passant d’un RAG classique à un système agentique capable de raisonner, utiliser des outils et gérer des workflows complexes.

##  Fonctionnalités

* 🤖 RAG Agentique (PDF + ChromaDB)
* 🔄 Workflows avec `StateGraph`
* 🧰 Tool Calling (`retriever_tool`, `get_employee_info`, `send_email`)
* 💾 Mémoire persistante avec `SqliteSaver`

##  Lancement

```bash
pip install -r requirements.txt
langgraph dev
```

##  Stack

LangChain • LangGraph • OpenAI • ChromaDB • Python
