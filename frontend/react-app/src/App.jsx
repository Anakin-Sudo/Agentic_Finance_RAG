import React, { useState, useEffect } from 'react';
import QueryBox from './components/QueryBox';
import SummaryCard from './components/SummaryCard';
import MetricsChart from './components/MetricsChart';
import CostDashboard from './components/CostDashboard';
import { queryRAG, fetchHealth } from './services/api';

function App() {
  const [answer, setAnswer] = useState('');
  const [sources, setSources] = useState([]);
  const [loading, setLoading] = useState(false);
  const [metrics, setMetrics] = useState(null);

  const handleQuery = async (query) => {
    setLoading(true);
    try {
      const data = await queryRAG(query);
      setAnswer(data.answer);
      setSources(data.sources);
    } catch (err) {
      setAnswer('Error fetching answer.');
      setSources([]);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    async function loadMetrics() {
      try {
        const data = await fetchHealth();
        setMetrics(data);
      } catch (err) {
        console.error('Failed to fetch metrics', err);
      }
    }
    loadMetrics();
  }, []);

  return (
    <div className="app">
      <h1>Agentic Finance RAG</h1>
      <QueryBox onSubmit={handleQuery} />
      {loading && <p>Loading…</p>}
      {!loading && answer && <SummaryCard answer={answer} sources={sources} />}
      {metrics && (
        <div className="metrics-section">
          <h2>System Metrics</h2>
          <ul>
            {Object.entries(metrics).map(([key, value]) => (
              <li key={key}>{key}: {value}</li>
            ))}
          </ul>
        </div>
      )}
      {/* Display cost metrics */}
      <CostDashboard />
    </div>
  );
}

export default App;