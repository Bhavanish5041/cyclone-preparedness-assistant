const http = require('http');

function getJson(url) {
  return new Promise((resolve, reject) => {
    http.get(url, (res) => {
      let data = '';
      res.on('data', chunk => data += chunk);
      res.on('end', () => resolve(JSON.parse(data)));
    }).on('error', reject);
  });
}

function wait(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

async function main() {
  for (let i = 0; i < 20; i++) {
    try {
      await getJson('http://localhost:9222/json/version');
      break;
    } catch {
      await wait(300);
    }
  }

  const version = await getJson('http://localhost:9222/json/version');
  const ws = new WebSocket(version.webSocketDebuggerUrl);
  let id = 1;
  const callbacks = new Map();

  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    if (msg.id && callbacks.has(msg.id)) {
      callbacks.get(msg.id)(msg);
      callbacks.delete(msg.id);
    }
  };

  await new Promise(resolve => ws.onopen = resolve);

  function send(method, params = {}) {
    return new Promise((resolve) => {
      const msgId = id++;
      callbacks.set(msgId, resolve);
      ws.send(JSON.stringify({ id: msgId, method, params }));
    });
  }

  const target = await send('Target.createTarget', { url: 'http://localhost:8000/docs' });
  const targetId = target.result.targetId;
  const session = await send('Target.attachToTarget', { targetId, flatten: true });
  const sessionId = session.result.sessionId;

  function evalJs(expression) {
    return new Promise((resolve) => {
      const msgId = id++;
      callbacks.set(msgId, (res) => {
        resolve(res.result ? res.result.result : null);
      });
      ws.send(JSON.stringify({
        id: msgId,
        sessionId,
        method: 'Runtime.evaluate',
        params: { expression, awaitPromise: true, returnByValue: true }
      }));
    });
  }

  // Poll until opblocks rendered
  for (let i = 0; i < 30; i++) {
    const count = await evalJs(`document.querySelectorAll('.opblock').length`);
    if (count?.value > 0) break;
    await wait(500);
  }

  // Find index of predict opblock
  const targetIndex = await evalJs(`
    (() => {
      const ops = Array.from(document.querySelectorAll('.opblock'));
      return ops.findIndex(op => {
        const text = op.innerText || '';
        return text.includes('/api/models/predict') && text.includes('POST');
      });
    })()
  `);
  console.log('Predict operation block index:', targetIndex?.value);
  const idx = targetIndex.value;

  // Click on the opblock summary
  console.log('Clicking to expand operation...');
  await evalJs(`
    (() => {
      const op = document.querySelectorAll('.opblock')[${idx}];
      op.querySelector('.opblock-summary').click();
    })()
  `);
  await wait(1000);

  // Read example value before clicking Try it out
  const exampleText = await evalJs(`
    (() => {
      const op = document.querySelectorAll('.opblock')[${idx}];
      const example = op.querySelector('.example pre, pre.microlight, .body-param__example pre');
      return example ? example.textContent : op.querySelector('.body-param')?.innerText;
    })()
  `);
  console.log('\n--- Rendered Example in Swagger UI ---');
  console.log(exampleText?.value?.substring(0, 400) + '...');

  // Click 'Try it out'
  console.log('\nClicking "Try it out"...');
  await evalJs(`
    (() => {
      const op = document.querySelectorAll('.opblock')[${idx}];
      op.querySelector('.try-out__btn').click();
    })()
  `);
  await wait(1000);

  // Read populated textarea value
  const taVal = await evalJs(`
    (() => {
      const op = document.querySelectorAll('.opblock')[${idx}];
      const ta = op.querySelector('textarea');
      return ta ? ta.value : null;
    })()
  `);
  console.log('\n========================================');
  console.log('SWAGGER UI POPULATED REQUEST BODY:');
  console.log('========================================');
  console.log(taVal?.value);

  // Click 'Execute'
  console.log('\nClicking "Execute" button in Swagger UI...');
  await evalJs(`
    (() => {
      const op = document.querySelectorAll('.opblock')[${idx}];
      op.querySelector('.btn.execute').click();
    })()
  `);

  // Wait for response to appear
  for (let i = 0; i < 20; i++) {
    const statusVal = await evalJs(`
      (() => {
        const op = document.querySelectorAll('.opblock')[${idx}];
        const statusEl = op.querySelector('.response-col_status');
        return statusEl ? statusEl.textContent.trim() : null;
      })()
    `);
    if (statusVal?.value) {
      console.log('\n========================================');
      console.log('SWAGGER UI EXECUTION RESULT:');
      console.log('========================================');
      console.log('Response Status Code:', statusVal.value);

      const respBody = await evalJs(`
        (() => {
          const op = document.querySelectorAll('.opblock')[${idx}];
          const bodyEl = op.querySelector('.responses-inner .microlight, .responses-inner pre');
          return bodyEl ? bodyEl.textContent.trim() : null;
        })()
      `);
      console.log('Response Body:\n', respBody?.value);
      break;
    }
    await wait(500);
  }

  await send('Target.closeTarget', { targetId });
  ws.close();
}

main().then(() => process.exit(0)).catch(err => { console.error(err); process.exit(1); });
