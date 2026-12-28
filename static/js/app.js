/* ===== DocuMind AI — Main JavaScript ===== */
(function(){
'use strict';

/* --- Theme Toggle --- */
(function initTheme(){
    var saved = localStorage.getItem('documind-theme');
    if(saved === 'light') document.body.classList.add('light-theme');
    var btn = document.getElementById('theme-toggle');
    if(btn){
        btn.addEventListener('click', function(){
            document.body.classList.toggle('light-theme');
            localStorage.setItem('documind-theme', document.body.classList.contains('light-theme') ? 'light' : 'dark');
        });
    }
})();

/* --- Mobile Sidebar --- */
(function initSidebar(){
    var ham = document.getElementById('hamburger-menu');
    var sidebar = document.getElementById('sidebar');
    var overlay = document.getElementById('sidebar-overlay');
    if(!ham || !sidebar) return;
    function open(){ sidebar.classList.add('open'); if(overlay) overlay.classList.add('open'); }
    function close(){ sidebar.classList.remove('open'); if(overlay) overlay.classList.remove('open'); }
    ham.addEventListener('click', open);
    if(overlay) overlay.addEventListener('click', close);
    // close on nav link click (mobile)
    sidebar.querySelectorAll('.nav-link').forEach(function(a){ a.addEventListener('click', close); });
})();

/* --- Toast Notifications --- */
window.showToast = function(msg, type, duration){
    type = type || 'info';
    duration = duration || 4000;
    var container = document.getElementById('toast-container');
    if(!container) return;
    var toast = document.createElement('div');
    toast.className = 'toast toast-' + type;
    toast.textContent = msg;
    container.appendChild(toast);
    setTimeout(function(){ toast.style.opacity = '0'; toast.style.transform = 'translateX(100%)'; setTimeout(function(){ toast.remove(); }, 300); }, duration);
};

/* --- File Upload --- */
(function initUpload(){
    var zone = document.getElementById('uploadZone');
    var input = document.getElementById('fileInput');
    var preview = document.getElementById('filePreview');
    var progress = document.getElementById('uploadProgress');
    var nameEl = document.getElementById('fileName');
    var sizeEl = document.getElementById('fileSize');
    var removeBtn = document.getElementById('removeFile');
    var uploadBtn = document.getElementById('uploadBtn');
    var fillBar = document.getElementById('progressFill');
    var statusEl = document.getElementById('statusText');
    if(!zone || !input) return;

    var selectedFile = null;
    var ALLOWED = ['pdf','png','jpg','jpeg'];
    var MAX = 50 * 1024 * 1024;

    function formatSize(b){ if(b < 1024) return b+' B'; if(b < 1048576) return (b/1024).toFixed(1)+' KB'; return (b/1048576).toFixed(1)+' MB'; }

    function selectFile(file){
        var ext = (file.name.split('.').pop() || '').toLowerCase();
        if(ALLOWED.indexOf(ext) === -1){ showToast('Unsupported format. Use PDF, JPG, JPEG or PNG.','error'); return; }
        if(file.size > MAX){ showToast('File too large (max 50 MB).','error'); return; }
        selectedFile = file;
        nameEl.textContent = file.name;
        sizeEl.textContent = formatSize(file.size);
        zone.style.display = 'none';
        preview.style.display = 'block';
    }

    zone.addEventListener('click', function(){ input.click(); });
    input.addEventListener('change', function(){ if(input.files[0]) selectFile(input.files[0]); });
    zone.addEventListener('dragover', function(e){ e.preventDefault(); zone.classList.add('dragover'); });
    zone.addEventListener('dragleave', function(){ zone.classList.remove('dragover'); });
    zone.addEventListener('drop', function(e){ e.preventDefault(); zone.classList.remove('dragover'); if(e.dataTransfer.files[0]) selectFile(e.dataTransfer.files[0]); });

    if(removeBtn) removeBtn.addEventListener('click', function(){
        selectedFile = null; input.value = '';
        preview.style.display = 'none';
        zone.style.display = '';
    });

    if(uploadBtn) uploadBtn.addEventListener('click', function(){
        if(!selectedFile) return;
        preview.style.display = 'none';
        progress.style.display = 'block';
        var steps = ['Uploading document…','Processing document…','Extracting text…','Classifying document…','Extracting information…','Generating summary…'];
        var step = 0;
        var stepTimer = setInterval(function(){ step++; if(step < steps.length){ statusEl.textContent = steps[step]; fillBar.style.width = Math.min(15 + step * 15, 85) + '%'; } }, 2500);

        var fd = new FormData();
        fd.append('document', selectedFile);
        var xhr = new XMLHttpRequest();
        xhr.open('POST', '/api/upload');
        xhr.onload = function(){
            clearInterval(stepTimer);
            fillBar.style.width = '100%';
            try{
                var d = JSON.parse(xhr.responseText);
                if(d.success){
                    statusEl.textContent = 'Done! Redirecting…';
                    showToast('Document processed successfully','success');
                    setTimeout(function(){ window.location.href = '/results/' + d.doc_id; }, 800);
                } else {
                    statusEl.textContent = 'Error: ' + (d.error || 'Processing failed');
                    showToast(d.error || 'Upload failed', 'error');
                    setTimeout(function(){ progress.style.display='none'; zone.style.display=''; }, 3000);
                }
            }catch(e){
                statusEl.textContent = 'Server error.';
                showToast('Server error','error');
            }
        };
        xhr.onerror = function(){ clearInterval(stepTimer); statusEl.textContent='Network error.'; showToast('Network error','error'); };
        xhr.send(fd);
    });
})();

})();
