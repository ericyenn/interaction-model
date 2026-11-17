export async function api<T>(path:string,body?:unknown,method?:string):Promise<T>{
 const response=await fetch(`/api${path}`,{method:method??(body===undefined?'GET':'POST'),headers:{'Content-Type':'application/json'},body:body===undefined?undefined:JSON.stringify(body)})
 if(!response.ok){let detail='Request failed';try{const data=await response.json();detail=typeof data.detail==='string'?data.detail:'Invalid request'}catch{/* keep a concise status */}throw new Error(detail)}
 return response.json()
}
