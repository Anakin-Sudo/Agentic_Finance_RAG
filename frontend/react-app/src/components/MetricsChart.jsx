import React from 'react';
import { LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid, ResponsiveContainer } from 'recharts';

/**
 * MetricsChart visualises KPI data over time using a simple line chart.
 * It expects an array of objects with keys `name` (x-axis) and
 * `value` (y-axis). For multiple series pass an array of keys via
 * `series` prop.
 */
export default function MetricsChart({ data, series = ['value'], title }) {
  return (
    <div className="metrics-chart">
      {title && <h3>{title}</h3>}
      <ResponsiveContainer width="100%" height={300}>
        <LineChart data={data} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
          <XAxis dataKey="name" />
          <YAxis />
          <CartesianGrid strokeDasharray="3 3" />
          <Tooltip />
          {series.map((key, idx) => (
            <Line key={key} type="monotone" dataKey={key} stroke={`hsl(${idx * 60},70%,50%)`} dot={false} />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}