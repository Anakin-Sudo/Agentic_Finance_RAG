import axios from 'axios';

const API_BASE = process.env.REACT_APP_API_BASE || 'http://localhost:8000';

export async function queryRAG(query, topK = 5) {
  const response = await axios.post(`${API_BASE}/query/`, { query, top_k: topK });
  return response.data;
}

// Ingestion has been decoupled from the FastAPI service. To add new
// documents run the ingestion pipeline separately (see README).

// Fetch basic health information (index size, timestamp).
export async function fetchHealth() {
  const response = await axios.get(`${API_BASE}/health/`);
  return response.data;
}

// Fetch cost metrics from the backend FinOps endpoint.
export async function fetchCost() {
  const response = await axios.get(`${API_BASE}/cost/`);
  return response.data;
}