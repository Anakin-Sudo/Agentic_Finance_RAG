import React, { useState, useEffect } from 'react';
import { fetchCost } from '../services/api';

/**
 * CostDashboard component displays current token usage and estimated
 * cost metrics for embeddings and completions. Data is fetched from
 * the backend `/cost` endpoint. You can embed this component in the
 * main App or render it on a dedicated page. It will automatically
 * refresh its data every 30 seconds.
 */
export default function CostDashboard() {
  const [metrics, setMetrics] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    let mounted = true;
    async function load() {
      try {
        const data = await fetchCost();
        if (mounted) setMetrics(data);
      } catch (err) {
        if (mounted) setError('Failed to load cost metrics');
        console.error(err);
      }
    }
    load();
    const id = setInterval(load, 30000);
    return () => {
      mounted = false;
      clearInterval(id);
    };
  }, []);

  if (error) {
    return <div className="cost-dashboard"><p>{error}</p></div>;
  }
  if (!metrics) {
    return <div className="cost-dashboard"><p>Loading cost metrics…</p></div>;
  }
  return (
    <div className="cost-dashboard">
      <h2>FinOps Cost Dashboard</h2>
      <ul>
        {Object.entries(metrics).map(([key, value]) => (
          <li key={key}><strong>{key}</strong>: {typeof value === 'number' ? value.toFixed(4) : value}</li>
        ))}
      </ul>
    </div>
  );
}