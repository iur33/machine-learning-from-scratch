import CodeMirror from 'codemirror'
import 'codemirror/mode/python/python'
import 'codemirror/addon/edit/matchbrackets'
import 'codemirror/addon/comment/comment'

export function mountEditor(area,onChange,onRun){
  const cm=CodeMirror.fromTextArea(area,{
    mode:{name:'python',version:3},
    screenReaderLabel:'Python 代码编辑器',
    lineNumbers:true,indentUnit:4,tabSize:4,indentWithTabs:false,
    lineWrapping:false,matchBrackets:true,viewportMargin:12,
    extraKeys:{
      'Ctrl-Enter':onRun,'Cmd-Enter':onRun,
      'Tab':cm=>cm.somethingSelected()?cm.indentSelection('add'):cm.replaceSelection(' '.repeat(4-cm.getCursor().ch%4)),
      'Shift-Tab':cm=>cm.indentSelection('subtract'),
      'Esc':cm=>cm.getInputField().blur(),
      'Ctrl-/':'toggleComment','Cmd-/':'toggleComment'
    }
  })
  cm.on('change',()=>onChange(cm.getValue()))
  cm.on('beforeChange',(editor,c)=>{
    if(c.origin==='setValue')return
    if(c.text.join('\n').length+editor.getValue().length>99000)c.cancel()
  })
  return cm
}
