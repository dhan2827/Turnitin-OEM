import assert from 'node:assert/strict'
import { test } from 'node:test'
import { createServer } from 'vite'

test('scan submission leaves source refresh at the backend default', async (t) => {
  const server = await createServer({
    configFile: false,
    server: { middlewareMode: true, ws: false, watch: null },
  })
  t.after(() => server.close())

  t.mock.method(globalThis, 'fetch', async (url, request) => {
    assert.ok(url.endsWith('/detect/'))
    assert.equal(request.method, 'POST')
    assert.equal(request.body.get('title'), 'Dokumen uji')
    assert.equal(request.body.get('file').name, 'uji.docx')
    assert.equal(request.body.has('refresh_sources'), false)
    return Response.json({ status: 'success' })
  })
  const storage = Object.getOwnPropertyDescriptor(globalThis, 'localStorage')
  Object.defineProperty(globalThis, 'localStorage', {
    configurable: true,
    value: { getItem: () => null },
  })
  t.after(() => {
    if (storage) Object.defineProperty(globalThis, 'localStorage', storage)
    else delete globalThis.localStorage
  })
  const { api } = await server.ssrLoadModule('/src/api/client.js')
  const file = new File(['dokumen uji'], 'uji.docx')
  assert.deepEqual(await api.detect('Dokumen uji', file), { status: 'success' })
  assert.equal(fetch.mock.callCount(), 1)
})
