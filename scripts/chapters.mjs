/** A chapter remains useful on GitHub. Strip only its link bar and turn
 *  public, same-book links back into local hashes for both offline formats. */
import {readFileSync} from 'node:fs'
export const pageRoot='https://iur33.github.io/dl-posttraining-handbook/'
export const repository='https://github.com/iur33/dl-posttraining-handbook'
export const marker='<!-- handbook-navigation -->'
export function navFor(c){
  const links=['[打开互动版]('+pageRoot+'#'+c.id+')']
  if(c.no!=='00'){
    links.push('[网页判题]('+pageRoot+'#'+c.id+'/ide)')
    links.push('[手写接口](../../labs/unit/'+c.id+'.py)')
    links.push('[参考实现](../../labs/solutions/'+c.id+'.py)')
  }else links.push('[手写练习](../../labs/README.md)')
  return '> '+links.join(' · ')+' '+marker
}
export function readChapter(file){
  const raw=readFileSync(file,'utf8').replace(/\r\n/g,'\n')
  const lines=raw.split('\n')
  if(lines[2]?.endsWith(marker)&&lines[3]==='')lines.splice(2,2)
  return lines.join('\n').replaceAll(']('+pageRoot+'#','](#')
}
