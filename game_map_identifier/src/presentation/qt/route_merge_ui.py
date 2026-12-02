"""Approved per-floor supplementation; explicit conflict decisions and revisions."""
from PySide6.QtWidgets import QHBoxLayout,QComboBox,QDialog,QCheckBox,QButtonGroup
from ...custom_routes import library,plan_route_merge,merge_route_floors,asset
from ...route_reconstruction import read_image,MODES
from ...route_pairing import floor_label
from .workspace_widgets import text,control,panel


class RouteMergeMixin:
    def begin_import(self,record=None):
        try:self.persist_draft()
        except Exception as exc:self.problem('草稿未保存','请重试后再开始新导入。',exc);return
        self.target_route_id=record['id'] if record else None
        self.merge_revision=None;self.merge_decisions={}
        self.original=self.source_path=self.work=self.candidate=None
        self.jobs=[];self.reviewed=set();self.skipped=set();self.corrections={}
        self.import_mode=record['mode'] if record else None
        if record:self.mode=record['mode']
        self.show_import()
        if record:self.message('正在补充：'+record['name']+' · '+record['map_id']+'号；已保存楼层默认保留')

    def merge_target(self):
        rid=getattr(self,'target_route_id',None)
        if not rid:return None
        record=next((r for r in library(self.root)['routes'] if r['id']==rid),None)
        if record is None:raise ValueError('目标路线已删除，请另存为新路线或重新选择目标')
        if self.candidate and (record['mode'],record['map_id'])!=(self.candidate['mode'],self.candidate['map_id']):
            raise ValueError('配对地图与补充目标不同，请重新配对或另存独立路线')
        return record

    def show_save(self):
        if not self.reviewed:self.message('请先核对至少一个重建楼层');return
        if getattr(self,'target_route_id',None):
            self.review_merge();return
        rows=[r for r in library(self.root)['routes'] if (r['mode'],r['map_id'])==(self.candidate['mode'],self.candidate['map_id'])]
        if not rows:self._show_save_new();return
        d=self.dialog('保存到哪一条路线？','layers',560)
        d.paragraph('可将这次楼层补充到已有路线，也可以另存独立版本。')
        combo=QComboBox();combo.addItem('另存为独立路线',None)
        for r in rows:combo.addItem(r['name']+' · '+' / '.join(floor_label(f) for f in r['floors']),r['id'])
        d.body.addWidget(combo)
        def choose():
            self.target_route_id=combo.currentData();self.merge_revision=None;self.merge_decisions={};d.accept()
            if self.target_route_id:self.review_merge()
            else:self._show_save_new()
        d.buttons('返回核对','继续',choose);d.exec()

    def review_merge(self):
        try:
            record=self.merge_target()
            plan=plan_route_merge(self.root,record['id'],self.candidate['mode'],self.candidate['map_id'],self.reviewed)
            if getattr(self,'merge_revision',None) and self.merge_revision!=plan['revision']:
                self.merge_revision=None;self.merge_decisions={}
                self.persist_draft()
                raise ValueError('目标路线在预览后发生变化，请再次打开保存并重新核对；当前成果已保留')
            self.merge_revision=plan['revision']
            self.merge_decisions={f:v for f,v in self.merge_decisions.items() if f in plan['conflicts']}
            self.persist_draft()
        except Exception as exc:self.problem('无法补充到当前路线','原图与重建结果已保留。可重新选择保存目标。',exc,retry=self.choose_merge_again,retry_label='重新选择目标');return
        conflicts=list(plan['conflicts'])
        def review(index):
            if index==len(conflicts):self.confirm_merge(record,plan);return
            from .route_studio import ImageCanvas
            floor=conflicts[index];job=next(j for j in self.jobs if j['floor']==floor)
            from pathlib import Path
            d=self.dialog('核对重复楼层 · '+floor_label(floor),'layers',900)
            d.paragraph(record['name']+' · 其他楼层不受影响。默认保留已有路线。')
            row=QHBoxLayout()
            for title,path in [('已保存的 '+floor_label(floor),asset(self.root,record['floors'][floor]['image'])),('本次重建的 '+floor_label(floor),Path(job['output'])/'rebuilt.png')]:
                card,col=panel(padding=16);col.addWidget(text(title,'sectionTitle'));canvas=ImageCanvas();canvas.set_image(read_image(path));canvas.setMinimumHeight(260);col.addWidget(canvas);row.addWidget(card,1)
            d.body.addLayout(row)
            group=QButtonGroup(d);keep=QCheckBox('保留已有楼层');replace=QCheckBox('替换为本次楼层')
            group.addButton(keep);group.addButton(replace);group.setExclusive(True)
            replace.setChecked(getattr(self,'merge_decisions',{}).get(floor)=='replace');keep.setChecked(not replace.isChecked())
            choice=QHBoxLayout();choice.addWidget(keep);choice.addWidget(replace);d.body.addLayout(choice)
            def done():
                self.merge_decisions[floor]='replace' if replace.isChecked() else 'keep'
                try:self.persist_draft()
                except Exception as exc:d.set_failure('选择未能保存，请重试。',exc);return
                d.accept();review(index+1)
            d.buttons('返回核对','确认选择，继续保存',done);d.exec()
        review(0)

    def choose_merge_again(self):
        self.target_route_id=None;self.merge_revision=None;self.merge_decisions={};self.show_save()

    def confirm_merge(self,record,plan):
        d=self.dialog('保存补充楼层','layers',580);d.body.addWidget(self.route_summary(record))
        added=' / '.join(floor_label(f) for f in plan['added']) or '无'
        replaced=' / '.join(floor_label(f) for f,v in self.merge_decisions.items() if v=='replace') or '无'
        d.paragraph('新增：'+added+'\n替换：'+replaced+'\n其余楼层保留，当前小抄与虚像应用选择保持不变。')
        def save():
            try:
                merge_route_floors(self.root,record['id'],self.candidate['mode'],self.candidate['map_id'],self.source_path,self.jobs,self.reviewed,
                    expected_revision=plan['revision'],decisions=self.merge_decisions)
            except Exception as exc:d.set_failure('补充未保存，已有路线仍保留。请检查后重试。',exc);return
            d.accept();self.complete_route_save('楼层已补充',record['name'])
        d.buttons('返回核对','保存补充',save);d.exec()

    def complete_route_save(self,title,name):
        import json
        from ...distribution import atomic_json
        warning=None
        try:
            if self.work and (self.work/'draft.json').exists():
                p=self.work/'draft.json';data=json.loads(p.read_text(encoding='utf-8'));data['completed']=True;atomic_json(p,data)
        except Exception as exc:warning=exc
        self.work=None;self.target_route_id=None;self.merge_revision=None;self.merge_decisions={}
        self.refresh_backend();self.show_library();self.toast(title,name)
        if warning:self.problem('路线已保存','草稿完成标记未更新，无需重复保存。',warning)
