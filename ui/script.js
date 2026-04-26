const ingestBtn = document.getElementById('ingestBtn');
const askBtn = document.getElementById('askBtn');
const fileInput = document.getElementById('fileInput');
const ingestResult = document.getElementById('ingestResult');
const queryInput = document.getElementById('queryInput');
const topKInput = document.getElementById('topK');
const answerEl = document.getElementById('answer');
const sourcesEl = document.getElementById('sources');

ingestBtn.addEventListener('click', async () => {
  const files = fileInput.files;
  if (!files || files.length === 0) {
    ingestResult.textContent = 'Select at least one file.';
    return;
  }

  ingestBtn.disabled = true;
  ingestResult.textContent = 'Indexing documents...';

  try {
    const form = new FormData();
    for (const file of files) {
      form.append('files', file);
    }

    const res = await fetch('/ingest', {
      method: 'POST',
      body: form,
    });

    const data = await res.json();
    ingestResult.textContent = `Processed ${data.files_processed} files, indexed ${data.chunks_indexed} chunks in ${data.vector_db}.`;
  } catch (err) {
    ingestResult.textContent = `Ingestion failed: ${err.message}`;
  } finally {
    ingestBtn.disabled = false;
  }
});

askBtn.addEventListener('click', async () => {
  const query = queryInput.value.trim();
  if (!query) {
    answerEl.textContent = 'Enter a question first.';
    return;
  }

  askBtn.disabled = true;
  answerEl.textContent = 'Thinking...';
  sourcesEl.innerHTML = '';

  try {
    const res = await fetch('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query,
        top_k: Number(topKInput.value || 4),
      }),
    });

    const data = await res.json();
    answerEl.textContent = data.answer;

    for (const source of data.sources || []) {
      const block = document.createElement('div');
      block.className = 'source-item';
      block.textContent = `${source.source} | chunk ${source.chunk_id} | score ${source.score.toFixed(3)}\n\n${source.text}`;
      sourcesEl.appendChild(block);
    }
  } catch (err) {
    answerEl.textContent = `Chat failed: ${err.message}`;
  } finally {
    askBtn.disabled = false;
  }
});
