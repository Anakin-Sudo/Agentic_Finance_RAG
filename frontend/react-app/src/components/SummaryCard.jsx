import React from 'react';

/**
 * SummaryCard displays an answer and its sources. The sources array
 * should contain objects with at least a `source` field; other
 * metadata will be displayed as JSON for transparency.
 */
export default function SummaryCard({ answer, sources }) {
  return (
    <div className="summary-card">
      <h2 className="summary-title">Answer</h2>
      <p className="summary-text">{answer}</p>
      {sources && sources.length > 0 && (
        <div className="sources">
          <h3>Sources</h3>
          <ul>
            {sources.map((src, idx) => (
              <li key={idx}>
                {src.source || 'Unknown'}
                { ' ' }
                <pre style={{ fontSize: '0.8em' }}>{JSON.stringify(src, null, 2)}</pre>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}